# Results

This directory contains precomputed results from the simulation
studies and the ROAMM analysis.

## 1. Simulation results

### 1.1 Precomputed scores

Lightweight score files are included in this repository to allow
visualisation of the simulation results without refitting the models.

| Simulation | File |
|---|---|
| Main simulation | [`main_simulation_scores.jls`](simulation/main_sim/main_simulation_scores.jls) |
| Additional simulation | [`additional_simulation_scores.jls`](simulation/additional_sim/additional_simulation_scores.jls) |

To visualise the results, open
[`simulation_results.jl`](../notebooks/simulation_results.jl)
in Pluto.

The following table summarises the available scores for each pipeline.

| Pipeline | Main simulation | Additional simulation |
|---|---|---|
| Standard decoding | `standard.condition`, `standard.continuous` | `standard` |
| rERP decoding | `rerp.condition`, `rerp.continuous` | `rerp` |
| Plain B2B | `plain_b2b` | `plain_b2b` |
| One-step B2B | `one_step_b2b` | — |
| Two-step B2B | `two_step_b2b` | `two_step_b2b` |

Both score files include the simulation configuration (`cfg`).

Decoding performance is measured using Pearson's correlation
coefficient (`r`). B2B results are visualised using signed
coefficients (`estimate_signed`).

### 1.2 Full results

Full simulation results, including simulated EEG data, event tables,
model outputs and fitted models, are stored on the CCS lab server
due to their size.

The following paths are relative to the project root.

| Simulation | File path |
|---|---|
| Main simulation | `results/simulation/main_sim/main_simulation_results.jls` |
| Additional simulation | `results/simulation/additional_sim/additional_simulation_results.jls` |

Access to the lab server and the project directory is required.

### 1.3 Main simulation — stored fields

The main simulation examines categorical and continuous predictors
under four scenarios: `clean`, `overlap`, `confound`, and `both`.

The full results are stored as a Julia `NamedTuple` in
`main_simulation_results.jls`.

#### Shared fields

| Field | Description |
|---|---|
| `cfg` | Simulation configuration (`ConditionContinuousConfig`) |
| `seed` | Random seed |
| `simulation` | Simulated continuous and epoched EEG data, event tables and time vectors |

#### Pipeline-specific fields

| Pipeline | Stored fields |
|---|---|
| `standard` | `condition`, `continuous`, `outer_nfolds`, `inner_nfolds`, `ridge_resolution` |
| `rerp` | `condition`, `continuous`, `outer_nfolds`, `inner_nfolds`, `ridge_resolution` |
| `plain_b2b` | `cross_val_reps`, `score_tables`, `fitted_models` |
| `one_step_b2b` | `cross_val_reps`, `score_tables`, `fitted_models` |
| `two_step_b2b` | `cross_val_reps`, `score_tables`, `fitted_models` |

### 1.4 Additional simulation — stored fields

The additional simulation examines three correlated continuous
predictors under two scenarios: `no_overlap` and `overlap`.

The full results are stored as a Julia `NamedTuple` in
`additional_simulation_results.jls`.

| Field | Description |
|---|---|
| `cfg_corr` | Simulation configuration (`CorrelatedContinuousConfig`) |
| `sim_corr` | Simulated continuous and epoched EEG data, event tables and time vectors |
| `standard_corr` | Standard decoding results |
| `rerp_corr` | rERP decoding results |
| `plain_b2b_corr` | Plain B2B results |
| `two_step_b2b_corr` | Two-step B2B results |

### 1.5 Loading results

The following example assumes that Julia is started from the
project root.

```julia
using Pkg
Pkg.activate(".")

using MScB2B
using Serialization

main = deserialize(
    "results/simulation/main_sim/main_simulation_scores.jls"
)

additional = deserialize(
    "results/simulation/additional_sim/additional_simulation_scores.jls"
)
```

Access the simulation configurations:

```julia
main.cfg
additional.cfg
```

Access decoding scores:

```julia
main.standard.condition
main.standard.continuous

main.rerp.condition
main.rerp.continuous

additional.standard
additional.rerp
```

Access B2B scores:

```julia
main.plain_b2b
main.one_step_b2b
main.two_step_b2b

additional.plain_b2b
additional.two_step_b2b
```

## 2. ROAMM results

The ROAMM analysis includes four pipelines:

- Standard decoding
- rERP decoding
- Plain B2B
- Two-step B2B

The results include decoding correlations, signed B2B coefficients,
predictor knockout effects (ΔR) and statistical comparisons.

ROAMM results are stored on the CCS lab server and are excluded
from this repository.

## 3. File format and compatibility

All `.jls` files are serialised using Julia's `Serialization`
standard library.

To load the results, activate the project environment and import
`MScB2B` before calling `deserialize()`.

Changes to custom type definitions or package versions may affect
compatibility with previously serialised results.