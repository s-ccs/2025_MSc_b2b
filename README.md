# MSc Thesis: Combining Overlap Correction and Back-to-Back Regression Methods to Analyse Eye-Tracking–EEG Co-registration Data during Natural Reading

**Author:** Yanhong Xu

**Supervisor:** Jun.-Prof. Dr. Benedikt Ehinger

**Primary examiner:** Prof. Dr. Sebastian Padó

**Year:** 2026


> [!NOTE]
> Precomputed scores are available in [results/](results/).
> Both simulation and ROAMM results can be visualised without
> refitting the models.
>
> For an overview of the research process, see the
> [progress log](_research/progress_log.md).


## Project Description

This thesis investigates how temporal overlap between fixation-related
responses and correlations among lexical predictors affect the analysis
of co-registered eye-tracking and EEG data during natural reading.

It combines regression-based event-related potential (rERP) estimation
for temporal overlap correction with back-to-back regression (B2B)
to disentangle the contributions of correlated predictors.

The proposed two-step approach is evaluated using simulations with
known ground truth and natural reading data from the ROAMM dataset.

### Research Questions

1. In simulations with known ground truth, does combining overlap
   correction with B2B regression improve the recovery of
   predictor-specific effects in the presence of temporal overlap
   and correlated predictors?

2. How does overlap correction affect decoding performance and B2B
   estimates of word length, word frequency and surprisal during
   natural reading in the ROAMM dataset?


## Analysis Pipelines

Five analysis pipelines were implemented to investigate different
combinations of temporal overlap correction and predictor
disentanglement.

The following table summarises the pipelines included in the final
results of each study.

| Pipeline | Main simulation | Additional simulation | ROAMM |
|---|:---:|:---:|:---:|
| [01 Standard decoding](src/pipelines/01_standard_decoding.jl) | ✓ | ✓ | ✓ |
| [02 rERP decoding](src/pipelines/02_rerp_decoding.jl) | ✓ | ✓ | ✓ |
| [03 Plain B2B](src/pipelines/03_plain_b2b.jl) | ✓ | ✓ | ✓ |
| [04 One-step B2B](src/pipelines/04_one_step_b2b.jl) | ✓ | — | — |
| [05 Two-step B2B](src/pipelines/05_two_step_b2b.jl) | ✓ | ✓ | ✓ |

### Simulation Studies

Two simulation studies with known ground truth were conducted using
[UnfoldSim.jl](https://github.com/unfoldtoolbox/UnfoldSim.jl).

- **Main simulation:** One categorical and one continuous predictor
  under four scenarios varying temporal overlap and predictor
  correlation.
- **Additional simulation:** Three correlated continuous predictors
  with and without temporal overlap.

### ROAMM Analysis

The empirical analysis examines three lexical predictors during
natural reading: word length, word frequency (Zipf scale) and word
surprisal (GPT-2).

The effects of overlap correction were evaluated using decoding
correlations (*r*), signed B2B coefficients (*S*) and predictor
knockout effects (ΔR).

Statistical inference was performed using two-sided Wilcoxon
signed-rank tests with threshold-free cluster enhancement (TFCE)
and 10,000 permutations.

![ROAMM results](plots/final_figures/roamm/roamm_stats.svg)

**Effects of overlap correction on decoding and B2B estimates in
ROAMM (N = 43).** Coloured curves show group averages for each
pipeline. Black curves represent paired differences
(corrected − uncorrected). Horizontal bars indicate significant
time points after TFCE correction (*p* < 0.05).

### Main Findings

- Combining rERP and B2B improved the recovery of predictor-specific
  effect timing in simulations.
- In ROAMM, early surprisal decoding may partly reflect information
  shared with word length and frequency.
- Both temporal overlap and predictor correlations should be
  considered when interpreting EEG decoding results.


## Getting Started

### Environment Setup

The project was developed using Julia 1.12.3.

Clone the repository and start Julia from the project root.

```bash
git clone https://github.com/s-ccs/2025_MSc_b2b.git
cd 2025_MSc_b2b
julia
```

Activate the project environment and install the dependencies.

```julia
using Pkg

Pkg.activate(".")
Pkg.instantiate()
```

### Exploring the Results

The following Pluto notebooks provide access to the simulation
and empirical results.

| Notebook | Description |
|---|---|
| [simulation_results.jl](notebooks/simulation_results.jl) | Results of both simulation studies |
| [roamm_results.jl](notebooks/roamm_results.jl) | ROAMM results and statistical analysis |
| [interactive_simulations/](notebooks/interactive_simulations/) | Interactive exploration of simulation settings |

To launch Pluto.jl from your default Julia environment, run:

```julia
using Pkg

Pkg.activate()
Pkg.add("Pluto")  # Only required for the initial installation

using Pluto
Pluto.run()
```

Open the desired notebook in Pluto.

Both results notebooks use precomputed scores and can be run
without refitting the models. The ROAMM notebook additionally
performs TFCE permutation tests, which may take several minutes.

See [results/README.md](results/README.md) for details about the
available scores.

### Reproducing the Analyses

#### Simulation

Simulation configurations and data generation functions are defined
in [src/simulations/](src/simulations/).

The [interactive simulation notebooks](notebooks/interactive_simulations/)
allow parameters such as noise levels, temporal overlap and predictor
correlations to be adjusted.

Standalone scripts for running the simulation analyses are available
in [scripts/simulation/](scripts/simulation/).

#### ROAMM

Reproducing the empirical analysis from raw data requires access
to the [ROAMM dataset](https://openneuro.org/datasets/ds007629/versions/1.3.0).

1. **Preprocessing:** Set up the Python environment using `uv sync`
   in [ROAMM_preprocessing/](ROAMM_preprocessing/) and run the numbered
   preprocessing scripts in numerical order.
2. **Model fitting:** Run the corresponding Julia scripts in
   [scripts/roamm/](scripts/roamm/). SLURM submission scripts are
   available in [scripts/slurm/](scripts/slurm/).
3. **Evaluation:** Run the B2B evaluation scripts for the plain
   and two-step B2B pipelines.
4. **Score extraction:** Collect participant-level scores from
   the saved model outputs.
5. **Visualisation and statistical analysis:** Open
   [roamm_results.jl](notebooks/roamm_results.jl) in Pluto.

> [!IMPORTANT]
> Local data paths and computing cluster settings may need to be
> adjusted before running the scripts.

#### Score Extraction

The precomputed score files can be regenerated from the full
model outputs using the following scripts.

| Script | Description |
|---|---|
| [collect_simulation_scores.jl](scripts/simulation/collect_simulation_scores.jl) | Extract scores from both simulation studies |
| [collect_roamm_scores.jl](scripts/roamm/collect_roamm_scores.jl) | Collect participant-level ROAMM scores across pipelines |


## Data Availability

The ROAMM dataset is publicly available on
[OpenNeuro](https://openneuro.org/datasets/ds007629/versions/1.3.0).

Precomputed scores are included in [results/](results/).
Exported figures are available in
[plots/final_figures/](plots/final_figures/).

Local copies of the ROAMM data and full model outputs are stored
on the CCS lab server and are excluded from this repository.


## Overview of Folder Structure

```text
.
├── _research/                     # Research notes and exploratory analyses
│   └── progress_log.md            # Research progress log
│
├── notebooks/                     # Pluto notebooks
│   ├── interactive_simulations/   # Interactive simulation notebooks
│   ├── simulation_results.jl      # Simulation results
│   └── roamm_results.jl           # ROAMM results and statistical analysis
│
├── plots/                         # Exported figures
│   ├── exploratory/               # Exploratory figures
│   └── final_figures/
│       ├── simulation/
│       └── roamm/
│
├── results/                       # Precomputed scores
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
├── scripts/                       # Scripts for running the analyses
│   ├── simulation/
│   ├── roamm/
│   └── slurm/
│
├── src/                           # Julia source code
│   ├── pipelines/                 # Analysis pipeline implementations
│   ├── plotting/                  # Visualisation functions
│   │   ├── simulation/
│   │   └── roamm/
│   ├── simulations/               # Simulation configurations
│   ├── statistics/                # Score extraction and TFCE analysis
│   └── MScB2B.jl                  # Main Julia module
│
├── report/                        # Thesis and presentations
├── Project.toml                   # Julia project dependencies
├── Manifest.toml                  # Julia package versions
├── .gitignore
└── README.md
```


## Bibliography

[refs.bib](report/typst-template/refs.bib)


## Development history

An overview of the development process and exploratory analyses
is available in the [progress log](_research/progress_log.md).