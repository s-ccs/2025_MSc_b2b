#!/usr/bin/env julia

import Pkg
Pkg.activate(joinpath(@__DIR__, ".."))

using Dates
using MScB2B
using Serialization

const PROJECT_ROOT = normpath(joinpath(@__DIR__, ".."))
const RESULTS_DIR = joinpath(PROJECT_ROOT, "results")
mkpath(RESULTS_DIR)

cfg_cond = MScB2B.ConditionContinuousConfig(
    n_trials = 1500,
    sfreq = 100.0,
    n_channels = 20,
    noiselevel = 0.3,
    channel_noise_sd = 0.3,
    β0_n170 = 5.0,
    β_condition = 3.0,
    β0_p300 = 5.0,
    β_continuous = 1.0,
    rho = 0.8,
    overlap_interval_ms = 250.0,
    onset_condition_bias = -0.6,
    shift_onset = false,
)

seed = 12
outer_nfolds = 5
inner_nfolds = 5
ridge_resolution = 10

println("01 - Standard decoding | Started: ", now(), " | Threads: ", Threads.nthreads())
println("Simulating $(cfg_cond.n_trials) trials per case (seed = $seed)")
flush(stdout)

sim_cond = MScB2B.simulate_cond_cont_cases(cfg_cond; seed = seed)

t_start = time()

println("Decoding condition ($outer_nfolds outer folds)")
flush(stdout)

standard_condition = MScB2B.run_standard_decoding(
    cfg_cond, sim_cond;
    target = :condition_num,
    nfolds = outer_nfolds,
    seed = seed,
)

println("Decoding continuous predictor ($outer_nfolds outer folds)")
flush(stdout)

standard_continuous = MScB2B.run_standard_decoding(
    cfg_cond, sim_cond;
    target = :continuous,
    nfolds = outer_nfolds,
    seed = seed,
)

elapsed_min = round((time() - t_start) / 60; digits = 2)

output_file = joinpath(RESULTS_DIR, "01_standard_decoding_results_no_shift_onset.jls")
serialize(output_file, (;
    cfg_cond,
    sim_cond,
    standard_condition,
    standard_continuous,
    outer_nfolds,
    inner_nfolds,
    ridge_resolution,
    seed,
))

println("Saved to ", output_file)
println("Standard decoding runtime: ", elapsed_min, " min")
println("Finished: ", now())
flush(stdout)