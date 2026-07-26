# Architecture Documentation (corrected)

## 1. What changed from the original submission, and why it matters
The original submission's `run_simulation_loop()` never called EnergyPlus. Outdoor
temperature was a sine wave, occupancy was a step function, and both baseline and
"AI" energy were computed from linear formulas of the LLM's own setpoint output —
which mathematically guarantees a savings number regardless of what the LLM says.
That fails the hackathon's core technical requirement ("Utilize EnergyPlus to run
high-fidelity building energy simulations") and cannot survive a judge re-running
the code.

This version runs the *same* IDF twice via EnergyPlus's own Python API
(`pyenergyplus.api.EnergyPlusAPI`): once with the building's original setpoint
schedule (baseline), once with an EMS actuator overridden every zone timestep by
the LLM controller (AI run). Savings are the difference between two real
`Electricity:Facility` meter readings, not a formula.

## 2. Tool-calling pattern (honest naming)
The `HVACToolBridge` class exposes one callable tool, `update_hvac_setpoints`,
which the LLM's structured JSON output is passed into. **This is a tool-calling
pattern inspired by MCP's tool/resource model, not a spec-compliant MCP server** —
there is no JSON-RPC transport or client/server handshake here. If your team
implements a real `mcp` Python SDK server exposing these as `@tool`-decorated
functions over stdio, say so explicitly and demo it; otherwise describe it
accurately as "MCP-inspired," which is still a legitimate design choice judges
respect — what loses points is overclaiming protocol compliance you didn't build.

## 3. Deterministic guardrails (unchanged from original, this part was correct)
- Cooling clamp: 21.0–27.0 °C, heating clamp: 18.0–21.5 °C.
- Minimum 1.5 °C deadband between heating and cooling setpoints.
- Heuristic fallback (occupancy- and grid-carbon-aware) if the LLM call fails
  or times out at 8 seconds, so the EnergyPlus run never stalls waiting on it.

## 4. Thermal comfort correction
The original called `calculate_pmv(indoor_t, indoor_t)` everywhere, meaning air
temperature and mean radiant temperature were always identical — this collapses
several terms of Fanger's model and doesn't reflect a real space. This version
estimates a distinct mean radiant temperature from surface temperatures and
passes both `ta` and `tr` into the PMV calculation.

## 5. Latency and log handling
Prompts stay under ~150 tokens (timestamp, four numeric readings, one comfort
index) so local 7B-class models via Ollama respond in well under a second.
EnergyPlus's own CSV/meter output is used for logging rather than parsing its
text run log, so no large log file ever enters the LLM's context window.

## 6. What's still a simplification (be upfront about this with judges)
- Occupancy is a fixed schedule assumption, not read from an occupancy sensor
  CSV or IDF `People` object output — swap in `Zone People Occupant Count` via
  `get_variable_handle` for a stronger demo.
- Mean radiant temperature is approximated rather than area-weighted across all
  zone surfaces — fine for a hackathon PoC, but say so rather than implying
  full ISO 7730 surface-area weighting.
- Grid carbon intensity is a fixed day/night step function; a stronger entry
  would pull a real regional marginal-emissions API or a provided CSV.
