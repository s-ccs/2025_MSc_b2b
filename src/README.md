# Source Code

The Julia module [MScB2B.jl](MScB2B.jl) contains the simulation
framework, analysis pipelines, visualisation functions and
statistical analysis tools.

## Analysis pipelines

| File | Description |
|---|---|
| [00_prepare_roamm_data.jl](pipelines/00_prepare_roamm_data.jl) | ROAMM data preparation and epoch extraction |
| [01_standard_decoding.jl](pipelines/01_standard_decoding.jl) | Standard decoding |
| [02_rerp_decoding.jl](pipelines/02_rerp_decoding.jl) | Overlap-corrected decoding |
| [03_plain_b2b.jl](pipelines/03_plain_b2b.jl) | Plain B2B regression |
| [04_one_step_b2b.jl](pipelines/04_one_step_b2b.jl) | One-step overlap-corrected B2B |
| [05_two_step_b2b.jl](pipelines/05_two_step_b2b.jl) | Two-step overlap-corrected B2B |
| [B2B_R_evaluation.jl](pipelines/B2B_R_evaluation.jl) | Predictive evaluation and knockout effects |

## Simulations

| File | Description |
|---|---|
| [ConditionContinuousSim.jl](simulations/ConditionContinuousSim.jl) | One categorical and one continuous predictor |
| [CorrelatedContinuousSim.jl](simulations/CorrelatedContinuousSim.jl) | Three correlated continuous predictors |

## Statistical analysis

| File | Description |
|---|---|
| [extract_roamm_scores.jl](statistics/extract_roamm_scores.jl) | Participant-level score extraction |
| [prepare_tfce_inputs.jl](statistics/prepare_tfce_inputs.jl) | Data preparation and participant matching |
| [roamm_tfce.jl](statistics/roamm_tfce.jl) | Wilcoxon signed-rank tests and TFCE correction |

## Visualisation

| Directory | Description |
|---|---|
| [simulation/](plotting/simulation/) | Simulation results |
| [roamm/](plotting/roamm/) | Pipeline comparisons, participant-level heatmaps and TFCE results |