# Extract simulation scores from the full model results.
# Only the data required for visualisation are retained.

import Pkg
Pkg.activate(joinpath(@__DIR__, "..", ".."))

using Serialization
import MScB2B

const RESULTS_DIR = joinpath(@__DIR__, "..", "..", "results", "simulation")


# -----------------
# Main simulation
# -----------------

main_dir = joinpath(RESULTS_DIR, "main_sim")

main_results = deserialize(
    joinpath(main_dir, "main_simulation_results.jls")
)

main_scores = (
    cfg = main_results.cfg,
    seed = main_results.seed,

    standard = (
        condition = main_results.standard.condition.scores,
        continuous = main_results.standard.continuous.scores,
    ),

    rerp = (
        condition = main_results.rerp.condition.scores,
        continuous = main_results.rerp.continuous.scores,
    ),

    plain_b2b = main_results.plain_b2b.score_tables,
    one_step_b2b = main_results.one_step_b2b.score_tables,
    two_step_b2b = main_results.two_step_b2b.score_tables,
)

serialize(
    joinpath(main_dir, "main_simulation_scores.jls"),
    main_scores,
)

@info "Main simulation scores saved."


# -----------------------
# Additional simulation
# -----------------------

additional_dir = joinpath(RESULTS_DIR, "additional_sim")

additional_results = deserialize(
    joinpath(additional_dir, "additional_simulation_results.jls")
)

additional_scores = (
    cfg = additional_results.cfg_corr,
    standard = additional_results.standard_corr.scores,
    rerp = additional_results.rerp_corr.scores,
    plain_b2b = additional_results.plain_b2b_corr.score_tables,
    two_step_b2b = additional_results.two_step_b2b_corr.score_tables,
)

serialize(
    joinpath(additional_dir, "additional_simulation_scores.jls"),
    additional_scores,
)

@info "Additional simulation scores saved."