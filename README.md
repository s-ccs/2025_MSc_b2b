# Combining Overlap Correction and Back-to-Back Regression Methods to Analyse Eye-Tracking–EEG Co-registration Data during Natural Reading

**Master's Thesis in Computational Linguistics**  
University of Stuttgart, 2026

**Author:** Yanhong Xu  
**Supervisor:** Jun.-Prof. Dr. Benedikt Ehinger  
**Primary examiner:** Prof. Dr. Sebastian Padó


## Project overview

This repository contains the simulation framework, analysis pipelines
and empirical results of my master's thesis.

The thesis investigates how temporal overlap between fixation-related
responses and correlations among lexical predictors affect the analysis
of co-registered eye-tracking and EEG data during natural reading.

It combines regression-based event-related potentials (rERP) for
overlap correction with back-to-back regression (B2B) for disentangling
the contributions of correlated predictors.


## Research questions

1. How do temporal overlap and predictor correlation affect decoding
   performance and the recovery of predictor-specific effects in
   simulated EEG data?

2. Does combining overlap correction with B2B regression improve the
   recovery of predictor-specific temporal effects?

3. How does overlap correction affect decoding performance and B2B
   estimates of word length, word frequency and surprisal during
   natural reading?


## Analysis pipelines

Five analysis pipelines were implemented to investigate different
combinations of overlap correction and predictor disentanglement.

| Pipeline | Main simulation | Additional simulation | ROAMM |
|---|:---:|:---:|:---:|
| 01 Standard decoding | ✓ | ✓ | ✓ |
| 02 rERP decoding | ✓ | ✓ | ✓ |
| 03 Plain B2B | ✓ | ✓ | ✓ |
| 04 One-step B2B | ✓ | — | — |
| 05 Two-step B2B | ✓ | ✓ | ✓ |

The implementations are available in [src/pipelines/](src/pipelines/).


## Simulation studies

Two simulation studies with known ground truth were conducted using
UnfoldSim.jl.

- **Main simulation:** One categorical and one continuous predictor
  under four scenarios varying temporal overlap and predictor
  correlation.
- **Additional simulation:** Three correlated continuous predictors
  with and without temporal overlap.

The simulation framework allows the effects of temporal overlap,
predictor correlation and noise to be investigated systematically.


## ROAMM analysis

The empirical analysis uses co-registered eye-tracking and EEG data
from the ROAMM natural reading dataset.

Three lexical predictors were investigated:

- Word length
- Word frequency (Zipf scale)
- Word surprisal (GPT-2)

The analysis compares decoding correlations (r), signed B2B
coefficients (S) and predictor knockout effects (ΔR) before and
after overlap correction.

Statistical inference was performed using Wilcoxon signed-rank tests
with threshold-free cluster enhancement (TFCE) and 10,000 permutations.
The statistical analysis includes 43 participants with data available
across all four pipelines.

![ROAMM results](plots/final_figures/roamm/roamm_stats.svg)

**Effects of overlap correction on decoding and B2B estimates (N = 43).**
Coloured curves show group averages for each pipeline.
Black curves represent paired differences between corrected and
uncorrected pipelines. Horizontal bars indicate significant time
points after TFCE correction (p < 0.05).

## Getting started

### Julia environment

The analysis was developed using Julia 1.12.3.

Clone the repository and start Julia from the project root.

```julia
using Pkg

Pkg.activate(".")
Pkg.instantiate()
```

### Viewing the results

The repository includes precomputed scores that allow the results
to be visualised without refitting the models.

Install Pluto.jl in your default Julia environment if needed.

```julia
using Pkg
Pkg.activate()
Pkg.add("Pluto")
```

Launch Pluto:

```julia
using Pluto
Pluto.run()
```

Open the following notebooks:

| Notebook | Description |
|---|---|
| [simulation_results.jl](notebooks/simulation_results.jl) | Results of both simulation studies |
| [roamm_results.jl](notebooks/roamm_results.jl) | ROAMM results and statistical analysis |
| [interactive_simulations/](notebooks/interactive_simulations/) | Interactive exploration of simulation settings |

The TFCE section of the ROAMM notebook runs permutation tests
locally and may take several minutes.

See [results/README.md](results/README.md) for details about the
precomputed scores.


## Reproducing the analyses

### Simulation

The simulation configurations and data generation functions are
defined in [src/simulations/](src/simulations/).

The interactive notebooks allow simulation parameters to be modified
and the analysis pipelines to be explored.

Standalone simulation scripts are available in
[scripts/simulation/](scripts/simulation/).

To extract lightweight scores from the full simulation results, run:

```bash
julia --project=. scripts/simulation/collect_simulation_scores.jl
```


### ROAMM preprocessing

ROAMM preprocessing is implemented in Python and managed using uv.

Python 3.12 or later is required.

```bash
cd ROAMM_preprocessing
uv sync
```

The preprocessing scripts are located in
[ROAMM_preprocessing/scripts/](ROAMM_preprocessing/scripts/)
and should be run in numerical order.

| Script | Description |
|---|---|
| `01_prepare_text.py` | Prepare reading materials |
| `02_compute_length_frequency.py` | Compute word length and frequency |
| `03_compute_surprisal.py` | Compute word surprisal |
| `04_prepare_fixation_events.py` | Extract and prepare fixation events |
| `05_merge_lexical_features.py` | Merge lexical predictors with fixation events |
| `06_export_all_eeg.py` | Export EEG data for the Julia pipelines |
| `07_quality_check.py` | Perform preprocessing quality checks |


### ROAMM model fitting and evaluation

The Julia scripts for fitting and evaluating the ROAMM models are
located in [scripts/roamm/](scripts/roamm/).

SLURM submission scripts are available in
[scripts/slurm/](scripts/slurm/).

After model fitting and B2B evaluation, collect the participant-level
scores from the project root:

```bash
julia --project=. scripts/roamm/collect_roamm_scores.jl
```

The resulting scores can be analysed using
[roamm_results.jl](notebooks/roamm_results.jl).


## Data availability

Precomputed simulation and ROAMM scores are provided in
[results/](results/).

Raw ROAMM data and full model outputs are excluded from this
repository. Reproducing the analyses from the original data requires
access to the corresponding datasets and adjustment of local
data paths.

Exported figures are available in
[plots/final_figures/](plots/final_figures/).


## Repository structure

```text
.
├── _research/                     # Exploratory analyses and research notes
├── notebooks/
│   ├── interactive_simulations/    # Interactive simulation notebooks
│   ├── simulation_results.jl       # Simulation results
│   └── roamm_results.jl            # ROAMM results and statistical analysis
│
├── plots/
│   ├── exploratory/               # Exploratory figures
│   └── final_figures/
│       ├── simulation/
│       └── roamm/
│
├── results/
│   ├── simulation/
│   │   ├── main_sim/
│   │   └── additional_sim/
│   ├── ROAMM/
│   └── README.md
│
├── ROAMM_preprocessing/           # Python preprocessing pipeline
│   ├── scripts/
│   ├── pyproject.toml
│   └── uv.lock
│
├── scripts/
│   ├── simulation/               # Simulation and score extraction scripts
│   ├── roamm/                    # ROAMM model fitting and evaluation
│   └── slurm/                    # SLURM submission scripts
│
├── src/
│   ├── pipelines/                # Analysis pipeline implementations
│   ├── plotting/                 # Visualisation functions
│   │   ├── simulation/
│   │   └── roamm/
│   ├── simulations/              # Simulation configurations and data generation
│   ├── statistics/               # Score extraction and TFCE analysis
│   └── MScB2B.jl                 # Main Julia module
│
├── report/                       # Thesis and presentation materials
├── Project.toml                  # Julia project dependencies
├── Manifest.toml                 # Julia package versions
└── README.md
```


## References

The bibliography is available in
[refs.bib](report/typst-template/refs.bib).

## Development history

An overview of the development process and exploratory analyses
is available in the [progress log](_research/progress_log.md).