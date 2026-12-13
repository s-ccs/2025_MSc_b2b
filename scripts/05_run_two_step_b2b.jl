#!/usr/bin/env julia

using Dates
using MScB2B
using Serialization

const PROJECT_ROOT = normpath(joinpath(@__DIR__, ".."))
const RESULTS_DIR = joinpath(PROJECT_ROOT, "results")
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
cross_val_reps = 3

println("05 - Two-step B2B | Started: ", now(), " | Threads: ", Threads.nthreads())
println("Simulating $(cfg.n_trials) trials per case (seed = $seed)")
flush(stdout)

cases = MScB2B.simulate_cond_cont_cases(cfg; seed = seed)

println("Running two-step B2B (cross_val_reps = $cross_val_reps)")
flush(stdout)

elapsed = @elapsed results = MScB2B.run_two_step_b2b(
    cfg, cases; cross_val_reps = cross_val_reps,
)

output_file = joinpath(RESULTS_DIR, "05_two_step_b2b_results_no_shift_onset.jls")
serialize(output_file, (
    cfg = cfg,
    seed = seed,
    cross_val_reps = cross_val_reps,
    score_tables = results.score_tables,
    fitted_models = results.fitted_models,
))

println("Saved to ", output_file)
println("Two-step B2B runtime: ", round(elapsed / 60; digits = 2), " min | Finished: ", now())
flush(stdout)