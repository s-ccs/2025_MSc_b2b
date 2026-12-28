module MScB2B

# Standard libraries
using Random
using LinearAlgebra
using Statistics
using Serialization

# Data handling
using DataFrames
using StatsModels
using NPZ

# Modelling
using MLJ
using MLJLinearModels: RidgeRegressor
using Unfold
using UnfoldSim
using UnfoldDecode

import Distributions

# Statistical analysis
using HypothesisTests: SignedRankTest
using ThresholdFreeClusterEnhancement: tfce

# Visualisation
using CairoMakie
using UnfoldMakie


# ------------
# Simulations
# ------------

include("simulations/ConditionContinuousSim.jl")
include("simulations/CorrelatedContinuousSim.jl")


# ---------------------------------------
# Data preparation and analysis pipelines
# ---------------------------------------

include("pipelines/00_prepare_roamm_data.jl")

include("pipelines/01_standard_decoding.jl")
include("pipelines/02_rerp_decoding.jl")
include("pipelines/03_plain_b2b.jl")
include("pipelines/04_one_step_b2b.jl")
include("pipelines/05_two_step_b2b.jl")

include("pipelines/B2B_R_evaluation.jl")


# ------------------------------------------------
# ROAMM score extraction and statistical analysis
# ------------------------------------------------

include("statistics/extract_roamm_scores.jl")
include("statistics/prepare_tfce_inputs.jl")
include("statistics/roamm_tfce.jl")


# ---------------------------
# Simulation visualisation
# ----------------------------

include("plotting/simulation/plot_decoding.jl")
include("plotting/simulation/plot_b2b.jl")
include("plotting/simulation/plot_correlated_decoding.jl")
include("plotting/simulation/plot_correlated_b2b.jl")


# ------------------------------------------------------------------
# ROAMM visualisation
# ------------------------------------------------------------------

include("plotting/roamm/plot_comparison.jl")
include("plotting/roamm/plot_heatmap.jl")
include("plotting/roamm/plot_tfce.jl")


# ------------------------------------------------------------------
# Exports
# ------------------------------------------------------------------

# Simulation configurations
export ConditionContinuousConfig, CorrelatedContinuousConfig
export simulate_cond_cont_cases, simulate_corr_cont_cases

# Analysis pipelines
export run_standard_decoding, run_rerp_decoding
export run_plain_b2b, run_one_step_b2b, run_two_step_b2b

# ROAMM data preparation
export concatenate_runs, prepare_roamm_epochs

# ROAMM model fitting
export fit_standard_decoding_roamm, fit_rerp_decoding_roamm
export fit_plain_b2b_roamm, fit_one_step_b2b_roamm, fit_two_step_b2b_roamm

# B2B evaluation
export predictive_evaluate_plain_b2b_roamm
export predictive_evaluate_two_step_b2b_roamm
export calculate_b2b_R

# ROAMM score extraction
export collect_roamm_scores

# Statistical analysis
export select_tfce_scores, scores_by_subject_and_time
export paired_score_matrix, wilcoxon_tfce
export significant_intervals, roamm_significance_table

# Simulation visualisation
export plot_standard_decoding, plot_b2b
export plot_correlated_decoding, plot_correlated_b2b
export plot_one_step_b2b_grid, plot_correlated_results

# ROAMM visualisation
export plot_roamm_comparison, plot_four_pipelines
export plot_score_heatmap, plot_roamm_tfce

end