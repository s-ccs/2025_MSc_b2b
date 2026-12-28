# Results

This directory contains precomputed scores for the simulation
studies and the ROAMM analysis.

## Simulation

| Pipeline | Main simulation | Additional simulation |
|---|---|---|
| Standard decoding | `standard.condition`, `standard.continuous` | `standard` |
| rERP decoding | `rerp.condition`, `rerp.continuous` | `rerp` |
| Plain B2B | `plain_b2b` | `plain_b2b` |
| One-step B2B | `one_step_b2b` | — |
| Two-step B2B | `two_step_b2b` | `two_step_b2b` |

Both score files include the simulation configuration (`cfg`).

- [Main simulation scores](simulation/main_sim/main_simulation_scores.jls)
- [Additional simulation scores](simulation/additional_sim/additional_simulation_scores.jls)

See [simulation_results.jl](../notebooks/simulation_results.jl)
for visualisation.

## ROAMM

| Pipeline | Available measures |
|---|---|
| Standard decoding | `decoding_r` |
| rERP decoding | `decoding_r` |
| Plain B2B | `b2b_S`, `abs_S`, `b2b_R`, `delta_R` |
| Two-step B2B | `b2b_S`, `abs_S`, `b2b_R`, `delta_R` |

- [ROAMM participant-level scores](ROAMM/all_roamm_scores.jls)

See [roamm_results.jl](../notebooks/roamm_results.jl)
for visualisation and statistical analysis.

## Full results

Full model outputs are stored on the CCS lab server
and are excluded from this repository.