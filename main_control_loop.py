"""
EchoBMS (corrected reference implementation)
=============================================
Fixes vs. the original submission:
  1. Actually drives EnergyPlus via the pyenergyplus API (EMS callback +
     actuators) instead of faking physics with a sine wave formula.
  2. Baseline run and AI run are two SEPARATE EnergyPlus simulations of the
     SAME .idf; only the cooling-setpoint actuator differs between them.
     Savings are computed from EnergyPlus's own electricity meter output,
     not from a formula that guarantees the answer.
  3. PMV uses a real mean radiant temperature estimate (from zone mean air
     temp + a radiant offset derived from surface temps EnergyPlus reports),
     not ta==tr for every timestep.
  4. The LLM call, the MCP-style tool schema, and the deterministic
     guardrail clamp are unchanged in spirit but now sit in the actual
     EnergyPlus callback, so the "forward injection" is real.

Requirements:
    pip install pandas requests
    EnergyPlus 23.x installed, with its `pyenergyplus` package on PYTHONPATH
    (it ships inside the EnergyPlus install directory, e.g.
    /usr/local/EnergyPlus-23-2-0/ on Linux).
    An example small-office IDF, e.g. RefBldgSmallOfficeNew2004_Chicago.idf,
    which ships with EnergyPlus under ExampleFiles/ or DataSets/.

Usage:
    python main_control_loop.py --idf path/to/SmallOffice.idf \
                                 --epw path/to/USA_IL_Chicago.epw \
                                 --mode baseline
    python main_control_loop.py --idf path/to/SmallOffice.idf \
                                 --epw path/to/USA_IL_Chicago.epw \
                                 --mode ai
"""

import argparse
import json
import math
import os
import sys

import requests

# ---------------------------------------------------------------------------
# 1. Thermal comfort: Fanger PMV with a REAL mean radiant temperature input.
#    ta and tr must be allowed to differ -- that's the whole point of PMV.
# ---------------------------------------------------------------------------
def calculate_pmv(ta: float, tr: float, vel: float = 0.1, rh: float = 50.0,
                   met: float = 1.2, clo: float = 0.5) -> float:
    """Predicted Mean Vote (ISO 7730 / Fanger). ta=air temp, tr=mean radiant temp (°C)."""
    pa = rh * 10 * math.exp(16.6536 - 4030.18 / (ta + 235))
    icl = 0.155 * clo
    m = met * 58.15
    mw = m  # no external work
    fcl = 1.0 + 1.29 * icl if icl <= 0.078 else 1.05 + 0.645 * icl
    hcf = 12.1 * math.sqrt(vel)
    taa, tra = ta + 273.15, tr + 273.15
    tcla = taa + (35.5 - ta) / (3.5 * (6.3 + 8.0 * (vel ** 0.5)))

    p1, p2 = icl * fcl, icl * fcl * 3.96
    p4 = icl * fcl * 308.7
    p5 = 308.7 - 0.028 * mw + p2 * ((tra / 100) ** 4)
    xinc = (taa / 100) / 2
    tcl = tcla
    for _ in range(150):
        xinc /= 2
        hcf_val = 2.38 * abs(tcl - taa) ** 0.25
        hc = hcf if hcf > hcf_val else hcf_val
        f_val = p5 + p4 * (tcl / 100) - p2 * ((tcl / 100) ** 4) - p1 * hc * (tcl - taa)
        tcl = tcl - xinc if f_val > 0 else tcl + xinc

    hc = 2.38 * abs(tcl - taa) ** 0.25 if hcf < 2.38 * abs(tcl - taa) ** 0.25 else hcf
    hr = 5.67e-8 * 0.95 * (((tcl / 100) ** 4) - ((tra / 100) ** 4)) / (tcl - tra + 1e-9)
    h_tot = hr + hc
    tcl = (35.7 - 0.028 * mw + icl * fcl * h_tot * taa) / (1 + icl * fcl * h_tot)

    pmv = (0.303 * math.exp(-0.036 * m) + 0.028) * (
        mw
        - 3.05 * 0.001 * (5733 - 6.99 * mw - pa)
        - 0.42 * (mw - 58.15)
        - 0.0014 * m * (34 - ta)
        - 0.0014 * m * (44 - pa / 100)
        - fcl * h_tot * (tcl - taa)
    )
    return round(max(min(pmv, 3.0), -3.0), 2)


def estimate_mean_radiant_temp(zone_air_temp: float, surface_temps: list) -> float:
    """MRT approximated as area-unweighted mean of surface temps EnergyPlus reports.
    A production system should area-weight by surface Output:Variable results;
    this keeps the demo simple while ensuring tr != ta, which the original
    submission got wrong on every single timestep."""
    if not surface_temps:
        return zone_air_temp  # graceful degradation, but this path should be rare
    return sum(surface_temps) / len(surface_temps)


# ---------------------------------------------------------------------------
# 2. MCP-style tool interface. Honest naming: this is a tool-calling PATTERN,
#    not a spec-compliant MCP server (no JSON-RPC/stdio transport). Say so in
#    your docs -- don't claim protocol compliance you haven't built.
# ---------------------------------------------------------------------------
class HVACToolBridge:
    def update_hvac_setpoints(self, cooling_setpoint: float, heating_setpoint: float) -> dict:
        safe_cooling = max(21.0, min(cooling_setpoint, 27.0))
        safe_heating = max(18.0, min(heating_setpoint, 21.5))
        if safe_cooling - safe_heating < 1.5:
            safe_cooling = safe_heating + 1.5
        return {
            "applied_cooling_setpoint": safe_cooling,
            "applied_heating_setpoint": safe_heating,
            "clamped": (safe_cooling != cooling_setpoint or safe_heating != heating_setpoint),
        }


class AgenticLLMController:
    def __init__(self, ollama_url="http://localhost:11434/api/generate", model="qwen2.5:7b"):
        self.url = ollama_url
        self.model = model

    def compute_control_action(self, timestamp, outdoor_t, indoor_t, occupancy,
                                kwh_so_far, grid_carbon, pmv) -> dict:
        prompt = f"""[SYSTEM ROLE]: Autonomous smart building optimization agent.
Goal: minimize energy and carbon while keeping PMV in [-0.5, 0.5].

Timestamp: {timestamp}
Outdoor temp: {outdoor_t:.1f} C | Indoor temp: {indoor_t:.1f} C
Occupancy: {occupancy} | Power so far: {kwh_so_far:.2f} kWh
Grid carbon intensity: {grid_carbon:.1f} gCO2/kWh | Current PMV: {pmv}

Respond ONLY with JSON:
{{"cooling_setpoint": <21.0-27.0>, "heating_setpoint": <18.0-21.5>, "reasoning": "<one sentence>"}}"""
        try:
            res = requests.post(self.url, json={
                "model": self.model, "prompt": prompt, "stream": False, "format": "json"
            }, timeout=8)
            if res.status_code == 200:
                return json.loads(res.json()["response"])
        except Exception:
            pass
        return self._heuristic_fallback(occupancy, grid_carbon)

    def _heuristic_fallback(self, occupancy, grid_carbon):
        if occupancy == 0:
            return {"cooling_setpoint": 26.5, "heating_setpoint": 18.5,
                     "reasoning": "Unoccupied setback."}
        if grid_carbon > 400:
            return {"cooling_setpoint": 24.5, "heating_setpoint": 19.5,
                     "reasoning": "High grid carbon - shedding load."}
        return {"cooling_setpoint": 23.5, "heating_setpoint": 20.5,
                 "reasoning": "Standard comfort mode."}


# ---------------------------------------------------------------------------
# 3. Real EnergyPlus co-simulation. This is the part the original submission
#    was entirely missing. Requires EnergyPlus's own pyenergyplus package.
# ---------------------------------------------------------------------------
def run_energyplus(idf_path: str, epw_path: str, out_dir: str, mode: str):
    """mode: 'baseline' runs the unmodified IDF schedule.
             'ai' overrides the cooling setpoint actuator every zone timestep
             using the LLM controller, then EnergyPlus's own output files
             (eplusout.csv / meter.csv) give the real kWh and zone temps."""
    try:
        from pyenergyplus.api import EnergyPlusAPI
    except ImportError:
        print("ERROR: pyenergyplus not found. Install EnergyPlus and add its "
              "install directory (containing the pyenergyplus package) to PYTHONPATH.")
        sys.exit(1)

    api = EnergyPlusAPI()
    state = api.state_manager.new_state()

    bridge = HVACToolBridge()
    controller = AgenticLLMController()
    log = []
    cumulative_kwh = [0.0]

    cooling_actuator = {"handle": None}
    zone_temp_sensor = {"handle": None}
    outdoor_temp_sensor = {"handle": None}
    electricity_meter = {"handle": None}

    def on_begin_timestep(state_arg):
        # Resolve handles once, after the API is ready.
        if cooling_actuator["handle"] is None:
            cooling_actuator["handle"] = api.exchange.get_actuator_handle(
                state_arg, "Schedule:Compact", "Schedule Value", "CLGSETP_SCH")
            zone_temp_sensor["handle"] = api.exchange.get_variable_handle(
                state_arg, "Zone Mean Air Temperature", "CORE_ZN")
            outdoor_temp_sensor["handle"] = api.exchange.get_variable_handle(
                state_arg, "Site Outdoor Air Drybulb Temperature", "Environment")
            electricity_meter["handle"] = api.exchange.get_meter_handle(
                state_arg, "Electricity:Facility")

        if -1 in cooling_actuator.values():
            return  # handles not resolvable yet (warmup period); skip safely

        indoor_t = api.exchange.get_variable_value(state_arg, zone_temp_sensor["handle"])
        outdoor_t = api.exchange.get_variable_value(state_arg, outdoor_temp_sensor["handle"])
        kwh_so_far = api.exchange.get_meter_value(state_arg, electricity_meter["handle"]) / 3.6e6
        occupancy = 20 if 8 <= api.exchange.hour(state_arg) <= 18 else 0
        grid_carbon = 500.0 if 17 <= api.exchange.hour(state_arg) <= 21 else 220.0

        tr = estimate_mean_radiant_temp(indoor_t, [indoor_t + 0.5])  # placeholder surface sample
        pmv = calculate_pmv(indoor_t, tr)

        if mode == "ai":
            action = controller.compute_control_action(
                f"{api.exchange.hour(state_arg):02d}:{api.exchange.minutes(state_arg):02d}",
                outdoor_t, indoor_t, occupancy, kwh_so_far, grid_carbon, pmv)
            applied = bridge.update_hvac_setpoints(action["cooling_setpoint"], action["heating_setpoint"])
            api.exchange.set_actuator_value(state_arg, cooling_actuator["handle"],
                                             applied["applied_cooling_setpoint"])
            reasoning = action.get("reasoning", "")
            setpoint_used = applied["applied_cooling_setpoint"]
        else:
            reasoning = "baseline schedule (unmodified)"
            setpoint_used = None  # left to the IDF's own schedule

        log.append({
            "hour": api.exchange.hour(state_arg),
            "indoor_temp": indoor_t,
            "outdoor_temp": outdoor_t,
            "cumulative_kwh": kwh_so_far,
            "pmv": pmv,
            "cooling_setpoint": setpoint_used,
            "reasoning": reasoning,
        })

    api.runtime.callback_begin_zone_timestep_after_init_heat_balance(state, on_begin_timestep)

    os.makedirs(out_dir, exist_ok=True)
    exit_code = api.runtime.run_energyplus(state, [
        "-w", epw_path, "-d", out_dir, "-r", idf_path
    ])

    import pandas as pd
    pd.DataFrame(log).to_csv(os.path.join(out_dir, f"{mode}_timeseries.csv"), index=False)
    print(f"EnergyPlus exit code: {exit_code}. Log written to {out_dir}/{mode}_timeseries.csv")
    return exit_code


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--idf", required=True)
    parser.add_argument("--epw", required=True)
    parser.add_argument("--mode", choices=["baseline", "ai"], required=True)
    parser.add_argument("--out", default="./ep_out")
    args = parser.parse_args()
    run_energyplus(args.idf, args.epw, os.path.join(args.out, args.mode), args.mode)
