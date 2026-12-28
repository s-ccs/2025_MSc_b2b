# Collect participant-level scores from all ROAMM pipelines.

import Pkg
Pkg.activate(joinpath(@__DIR__, "..", ".."))

using Serialization
import MScB2B

const ROAMM_DIR = joinpath(@__DIR__, "..", "..", "results", "ROAMM")

scores = MScB2B.collect_roamm_scores(ROAMM_DIR)

serialize(
    joinpath(ROAMM_DIR, "all_roamm_scores.jls"),
    scores,
)

@info "ROAMM scores saved."