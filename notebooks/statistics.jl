### A Pluto.jl notebook ###
# v0.20.21

using Markdown
using InteractiveUtils

# ╔═╡ 816d2d3a-e29c-11f1-a28e-93416267e337
begin
    import Pkg
    Pkg.activate(joinpath(@__DIR__, ".."))
end

# ╔═╡ ea545621-fd05-479f-9a3a-ad4c5e121fca
begin
	using ThresholdFreeClusterEnhancement
	using CairoMakie
	using UnfoldMakie
	using UnfoldSim
	using Random, Statistics, LinearAlgebra
	using DataFrames
end

# ╔═╡ 11cec08a-a68b-41c5-9150-994103b55500
using HypothesisTests: SignedRankTest

# ╔═╡ 2cd05dd1-33e5-49d2-907d-e4e2b0811ea5
# Load the results

begin
   
    using Serialization: deserialize
    import MScB2B
    import Unfold

	function load_roamm_outputs(root)
		folders = (
			standard     = "standard_decoding",
			rerp         = "rerp",
			plain_fit    = "plain_b2b",
			two_step_fit = "two_step_roamm",
			plain_eval   = "plain_b2b_evaluation",
			two_step_eval = "two_step_b2b_evaluation",
		)
	
		files_by_pipeline = map(folders) do folder
			files_by_subject = Dict{String,String}()
	
			for path in readdir(joinpath(root, folder); join=true)
				isfile(path) && !endswith(path, ".tmp") || continue
				match_result = match(r"^(sub-\d+)(?=[_.-]|$)", basename(path))
				isnothing(match_result) && continue
	
				subject = String(match_result.captures[1])
				files_by_subject[subject] = path
			end
	
			 return files_by_subject
		end
	
		subject_sets = [Set(keys(files)) for files in values(files_by_pipeline)]
		complete_subjects = intersect(subject_sets...)
	
		return Dict(
			subject => map(files -> deserialize(files[subject]), files_by_pipeline)
			for subject in complete_subjects
		)
	end
end

# ╔═╡ 61fda2c1-18f6-4a16-9a4d-83e8deda1910
md"""
# Helper Function
"""

# ╔═╡ 852c3190-7be8-41c3-b1f0-38348700fd8e
# convert each kind of result into rows
begin
    function decoding_rows(result, subject, pipeline)
        scores = select(result.scores, :target, :time, :r => :value)
        scores.target = string.(scores.target)
        scores.time = Float64.(scores.time)

        return insertcols!(scores,
            :subject => string(subject),
            :pipeline => pipeline,
            :measure => "decoding_r",
        )
    end

    function b2b_evaluation_rows(saved_result, subject, pipeline, default_predictors)
    	evaluation = hasproperty(saved_result, :evaluation) ?
        	saved_result.evaluation : saved_result
    	predictors = hasproperty(saved_result, :predictors) ?
        	saved_result.predictors : default_predictors

    	times = Float64.(evaluation.times)
		tables = DataFrame[]
		
		for (measure, values) in (("b2b_R", evaluation.R), ("delta_R", evaluation.delta_R))
	        for (index, predictor) in enumerate(predictors)
	           push!(tables, DataFrame(
                    subject = subject,
                    target = string(predictor),
                    time = times,
                    value = Float64.(values[:, index + 1]),  # intercept.
                    pipeline = pipeline,
                    measure = measure,
                ))
	        end
    	end

		return vcat(tables...)
	end

	function collect_tfce_scores(roamm_outputs, default_predictors)
	    tables = DataFrame[]
	
	    for subject in sort(collect(keys(roamm_outputs)))
	        outputs = roamm_outputs[subject]
	
	        push!(tables,
	            decoding_rows(outputs.standard, subject, "standard"),
	            decoding_rows(outputs.rerp, subject, "rerp"),
	            b2b_evaluation_rows(
	                outputs.plain_eval, subject, "plain", default_predictors
	            ),
	            b2b_evaluation_rows(
	                outputs.two_step_eval, subject, "two_step", default_predictors
	            ),
	        )
	    end
	
	    return vcat(tables...)
	end
end

# ╔═╡ f23f4785-fcbf-4944-b102-de13fc403600
begin
	function select_tfce_scores(scores, measure, pipeline, predictor, window)
	    lo, hi = window
	    return filter(scores) do row
	        row.measure == measure &&
	            row.pipeline == pipeline &&
	            row.target == string(predictor) &&
	            lo <= row.time <= hi
	    end
	end
	
	function scores_by_subject_and_time(rows)
	    ordered = sort(rows, [:time, :subject])
	    subjects = sort(unique(ordered.subject))
	    times = unique(ordered.time)
	
	    D = reshape(ordered.value, length(subjects), length(times))
	    return (; subjects, times, D)
	end
end

# ╔═╡ 4821b02e-c1d0-4177-85c0-9154ca4a0cbf
function paired_score_matrix(scores, measure, reference, comparison, predictor, window)
    reference_rows = select_tfce_scores(scores, measure, reference, predictor, window)
    comparison_rows = select_tfce_scores(scores, measure, comparison, predictor, window)

	paired = innerjoin(
		select(reference_rows, :subject, :time, :value => :reference),
		select(comparison_rows, :subject, :time, :value => :comparison);
		on = [:subject, :time],
	)

	paired.value = paired.comparison .- paired.reference
	return scores_by_subject_and_time(paired)
end

# ╔═╡ 8684057e-74e3-4aec-a9a2-415a3ecdbe65
md"""
# stats
"""

# ╔═╡ f0425caa-f0fb-4295-b3c9-c1b8d7452b69
md"""
# Settings
"""

# ╔═╡ 3df1b304-d64b-436c-add0-a33259862549
# Define the comparisons
begin
    tfce_predictors = (:word_length, :frequency_zipf, :word_surprisal)
    tfce_window = (-0.1, 1.0)
    tfce_nperm = 10_000


	tfce_above_chance = (
		("decoding_r", "standard"),
		("decoding_r", "rerp")
	)
    tfce_comparisons = (
        ("decoding_r", "standard", "rerp"),
		("b2b_R", "plain", "two_step"),
        ("delta_R", "plain", "two_step"),
    )

	roamm_root = joinpath(@__DIR__, "..", "slurm_results", "models", "roamm")
	roamm_outputs = load_roamm_outputs(roamm_root)
	length(roamm_outputs)
	tfce_scores = collect_tfce_scores(roamm_outputs, tfce_predictors)


	# # Saved ridge correlations are used directly, with zero as the reference.
    tfce_chance_inputs = Dict(
        (measure, pipeline, predictor) => scores_by_subject_and_time(
            select_tfce_scores(tfce_scores, measure, pipeline, predictor, tfce_window)
        )
        for (measure, pipeline) in tfce_above_chance
        for predictor in tfce_predictors
    )

    tfce_paired_inputs = Dict(
        (measure, reference, comparison, predictor) => paired_score_matrix(
            tfce_scores, measure, reference, comparison, predictor, tfce_window
        )
        for (measure, reference, comparison) in tfce_comparisons
        for predictor in tfce_predictors
    )
end

# ╔═╡ ab167e04-59dc-4dbe-a878-eb1b74b9d8ce
begin
	ridge_overlap = wilcoxon_tfce(
	    tfce_paired_inputs[("decoding_r", "standard", "rerp", :word_length)];
	    nperm = tfce_nperm,
	)
	
	ridge_overlap[ridge_overlap.p_fwe_time .< 0.05, :]
end

# ╔═╡ 0a036606-e5ac-4ce3-b5bc-faa87b3b9660
begin
	input = tfce_paired_inputs[("decoding_r", "standard", "rerp", :word_length)]
	
	size(input.D)  # (number of matched subjects, number of shared time points)
	input.times[1]
	input.D[:, 1]  # rerp − standard for every subject at that first latency
end

# ╔═╡ 2d694810-d86b-4972-aca5-1c9e1383eb62
md"""
# Define the paired TFCE test
"""

# ╔═╡ 768ed466-60a4-4dd4-9e3a-44795da857c9
# ╠═╡ disabled = true
#=╠═╡
function paired_tfce(x; n_tests, nperm, seed=12, alpha=0.05)
	difference = x.after .- x.before

	n_times, n_subjects = size(difference)
	data = reshape(difference, n_times, 1, n_subjects)

	adjacency = [abs(i - j) == 1 for i in 1:n_times, j in 1:n_times]
	p_fwe, _ = permutation_test(
		data, adjacency;
		E=1, H=2, two_sided=true,
		nperm=nperm, seed=seed, method=:count
	)

	p_fwe_time = vec(p_fwe)
	p_fwe_family = min.(1.0, n_tests .* p_fwe_time)

	return DataFrame(;
		time = x.times,
		mean_before = vec(mean(x.before; dims=2)),
		mean_after = vec(mean(x.after; dims=2)),
		mean_difference = vec(mean(difference; dims=2)),
		p_fwe_time,
		p_fwe_family,
		significant = p_fwe_family .< alpha
	)
end
  ╠═╡ =#

# ╔═╡ d18e717c-24b7-4525-b601-6266de15676d
function wilcoxon_tfce(input; nperm = 10_000, two_sided = true, seed = 12)
    D = input.D  # subjects × time
    n_subjects, n_times = size(D)
    signed_ranks = zeros(n_subjects, n_times)

    for (t, scores) in enumerate(eachcol(D))
        nonzero = scores .!= 0
        any(nonzero) || continue

        ranks = SignedRankTest(collect(scores)).ranks
        weight = sqrt(sum(abs2, ranks))
        signed_ranks[nonzero, t] = sign.(scores[nonzero]) .* ranks ./ weight
    end

    # Each column is a sign pattern. Column 1 is the observed data.
    signs = rand(MersenneTwister(seed), [-1.0, 1.0], n_subjects, nperm + 1)
    signs[:, 1] .= 1.0
    statistics = transpose(signed_ranks) * signs  # time × sign pattern

    adjacency = [abs(i - j) == 1 for i in 1:n_times, j in 1:n_times]
    enhanced = tfce(statistics, adjacency; E = 1, H = 2, two_sided = two_sided)

    observed = abs.(enhanced[:, 1])
    null_maxima = [maximum(abs, curve) for curve in eachcol(@view enhanced[:, 2:end])]
    p_fwe_time = [
        (1 + count(>=(score), null_maxima)) / (nperm + 1)
        for score in observed
    ]

    return DataFrame(time = input.times, p_fwe_time = p_fwe_time)
end

# ╔═╡ 45ff0b0e-f5d5-4b22-af0e-ae3d34738381
# ╠═╡ disabled = true
#=╠═╡
begin
	function wilcoxon_tfce(input; nperm = 10_000, two_sided = true, seed = 12)
		D = input.D # subjects x time
		n_subjects, n_times = size(D)
		signed_ranks = zeros(n_subjects, n_times)

		for (t, d) in enumerate(eachcol(D))
			ranks = SignedRankTest(d). ranks
			signed_ranks[nonzero, t] = sign.(d[nonzero]) .* ranks ./ sqrt(sum(abs2, ranks))
		end

		# Colum 1 is the observed data. Other columns flip whole parricipant curves
		flips = rand(MersenneTwister(seed), [-1.0, 1.0], n_subjects, nperm + 1)
		flips[:, 1] .= 1
		statistics = transpose(signed_ranks) * flips # time x sign pattern

		adjacency = [abs(i - j) == 1 for i in 1:n_times, j in 1:n_times]
		enhanced = tfce(statistics, adjacency; E = 1, H = 2, two_sided = two_sided)

		observeed = abs.(enhanced[:, 1])
		null_max = vec(maximum(abs.(enhanced[:, 2:end]); dims = 1))
    	p_fwe_time = [(1 + count(>=(score), null_max)) / (nperm + 1) for score in observed]

    	return DataFrame(time = input.times, p_fwe_time = p_fwe_time)
	end
end

		
  ╠═╡ =#

# ╔═╡ Cell order:
# ╠═816d2d3a-e29c-11f1-a28e-93416267e337
# ╠═ea545621-fd05-479f-9a3a-ad4c5e121fca
# ╟─61fda2c1-18f6-4a16-9a4d-83e8deda1910
# ╠═11cec08a-a68b-41c5-9150-994103b55500
# ╠═2cd05dd1-33e5-49d2-907d-e4e2b0811ea5
# ╠═852c3190-7be8-41c3-b1f0-38348700fd8e
# ╠═f23f4785-fcbf-4944-b102-de13fc403600
# ╠═4821b02e-c1d0-4177-85c0-9154ca4a0cbf
# ╟─8684057e-74e3-4aec-a9a2-415a3ecdbe65
# ╠═d18e717c-24b7-4525-b601-6266de15676d
# ╠═ab167e04-59dc-4dbe-a878-eb1b74b9d8ce
# ╠═45ff0b0e-f5d5-4b22-af0e-ae3d34738381
# ╟─f0425caa-f0fb-4295-b3c9-c1b8d7452b69
# ╠═3df1b304-d64b-436c-add0-a33259862549
# ╠═0a036606-e5ac-4ce3-b5bc-faa87b3b9660
# ╟─2d694810-d86b-4972-aca5-1c9e1383eb62
# ╠═768ed466-60a4-4dd4-9e3a-44795da857c9
