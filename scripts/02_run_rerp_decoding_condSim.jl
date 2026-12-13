#!/usr/bin/env julia

import Pkg
Pkg.activate(joinpath(@__DIR__, ".."))

using Dates
using MScB2B
using Serialization

const PROJECT_ROOT = normpath(joinpath(@__DIR__, ".."))
const RESULTS_DIR = joinpath(
    PROJECT_ROOT, "results", "final", "simulation_condition_continuous"
)
mkpath(RESULTS_DIR)

cfg = MScB2B.ConditionContinuousConfig(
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
nfolds = 5
ridge_tuning_nfolds = 5
ridge_tuning_resolution = 10

model = MScB2B.UnfoldDecode.tunemodel(
    MScB2B.RidgeRegressor(fit_intercept = true);
    nfolds = ridge_tuning_nfolds,
    resolution = ridge_tuning_resolution,
    measure = MScB2B.MLJ.rms,
)

println("02 - rERP decoding | Started: ", now(), " | Threads: ", Threads.nthreads())
println("Simulating $(cfg.n_trials) trials per case (seed = $seed)")
flush(stdout)

simulation = MScB2B.simulate_cond_cont_cases(cfg; seed = seed)

t_start = time()

println("Decoding condition ($nfolds outer folds)")
flush(stdout)

condition_results = MScB2B.run_rerp_decoding(
    cfg, simulation;
    model = model,
    target = :condition_num,
    nfolds = nfolds,
)

println("Decoding continuous predictor ($nfolds outer folds)")
flush(stdout)

continuous_results = MScB2B.run_rerp_decoding(
    cfg, simulation;
    model = model,
    target = :continuous,
    nfolds = nfolds,
)

elapsed_min = round((time() - t_start) / 60; digits = 2)

output_file = joinpath(RESULTS_DIR, "02_rerp_decoding_results_no_shift_onset.jls")
serialize(output_file, (;
    cfg,
    seed,
    nfolds,
    ridge_tuning_nfolds,
    ridge_tuning_resolution,
    condition_results,
    continuous_results,
))

println("Saved to ", output_file)
println("rERP decoding runtime: ", elapsed_min, " min")
println("Finished: ", now())
flush(stdout)