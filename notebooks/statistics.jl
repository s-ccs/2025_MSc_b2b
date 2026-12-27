### A Pluto.jl notebook ###
# v1.1.2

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
    	standard     = "01_standard_decoding",
    	rerp         = "02_rerp_decoding",
	    plain_fit    = "03_plain_b2b",
    	two_step_fit = "05_two_step_b2b",
    	plain_eval   = "03_plain_b2b_evaluation",
    	two_step_eval = "05_two_step_b2b_evaluation",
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



	function b2b_coefficient_rows(fit, subject, pipeline, predictors)
	    coefficients = DataFrame(Unfold.coeftable(fit))
	    signed_scores = select(
	        coefficients, :coefname => :target, :time, :estimate => :value
	    )
	    signed_scores.target = replace.(string.(signed_scores.target), r"_c$" => "")
	    signed_scores.time = Float64.(signed_scores.time)
	
	    targets = string.(predictors)
	    filter!(row -> row.target in targets, signed_scores)
	
	    insertcols!(signed_scores,
	        :subject => subject,
	        :pipeline => pipeline,
	        :measure => "b2b_S",
	    )
	
	    magnitude_scores = copy(signed_scores)
	    magnitude_scores.value = abs.(signed_scores.value)
	    magnitude_scores.measure .= "abs_S"
	
	    return vcat(signed_scores, magnitude_scores)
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
				  b2b_coefficient_rows(
        			outputs.plain_fit.b2b_fit_plain,
        			subject, "plain", default_predictors,
    			),
			    b2b_coefficient_rows(
			        outputs.two_step_fit.b2b_fit_corrected,
			        subject, "two_step", default_predictors,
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

“At which latencies is the difference across participants larger than we’d expect under a no-effect null, after accounting for the fact that we searched the whole time window?” 

“How often did a random curve produce a TFCE score this large anywhere in the time window?”
"""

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

# ╔═╡ a0d106e9-10f8-4cf5-9ca7-99e152bb0fda
md"""
# Stats test
"""

# ╔═╡ f0425caa-f0fb-4295-b3c9-c1b8d7452b69
md"""
# Settings
"""

# ╔═╡ 3df1b304-d64b-436c-add0-a33259862549
# Define the comparisons
begin
    tfce_predictors = (:word_length, :frequency_zipf, :word_surprisal)
    tfce_window = (-0.5, 1.0)
    tfce_nperm = 10_000


	tfce_above_chance = (
		("decoding_r", "standard"),
		("decoding_r", "rerp"),
		("b2b_R", "plain"),
    	("b2b_R", "two_step"),
		("b2b_S", "plain"),
		("b2b_S", "two_step"),
		("abs_S", "plain"),
		("abs_S", "two_step"),
		("delta_R", "plain"),
		("delta_R", "two_step")
	)
    tfce_comparisons = (
        ("decoding_r", "standard", "rerp"),
		("b2b_R", "plain", "two_step"),
		("b2b_S", "plain", "two_step"),
		("abs_S",      "plain",    "two_step"),
        ("delta_R", "plain", "two_step"),
    )

	roamm_root = joinpath(@__DIR__, "..", "results", "ROAMM", "models")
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

# ╔═╡ 0a036606-e5ac-4ce3-b5bc-faa87b3b9660
begin
	input = tfce_paired_inputs[("decoding_r", "standard", "rerp", :word_length)]
	
	size(input.D)  # (number of matched subjects, number of shared time points)
	input.times[1]
	input.D[:, 1]  # rerp − standard for every subject at that first latency
end

# ╔═╡ ab167e04-59dc-4dbe-a878-eb1b74b9d8ce
begin
	ridge_overlap = wilcoxon_tfce(
	    tfce_paired_inputs[("decoding_r", "standard", "rerp", :word_length)];
	    nperm = tfce_nperm,
	)
	
	ridge_overlap[ridge_overlap.p_fwe_time .< 0.05, :]
end

# ╔═╡ 0f768365-ca6d-4c1a-916a-de388db3599e
begin
    # One-sided for ridge r and B2B R. Two-sided for signed B2B S.
    chance_results = Dict(
        (measure, pipeline, predictor) => wilcoxon_tfce(
            input;
            nperm = tfce_nperm,
            two_sided = measure == "b2b_S",
        )
        for ((measure, pipeline, predictor), input) in tfce_chance_inputs
    )

    # Two-sided paired comparisons of overlap correction.
    paired_results = Dict(
        key => wilcoxon_tfce(input; nperm = tfce_nperm, two_sided = true)
        for (key, input) in tfce_paired_inputs
    )

    (zero_reference = length(chance_results), paired = length(paired_results))
end

# ╔═╡ 97763faf-4c58-49ce-8f1e-766b764f0886
# ╠═╡ disabled = true
#=╠═╡
frequency_delta_R = paired_results[
    ("delta_R", "plain", "two_step", :frequency_zipf)
]
  ╠═╡ =#

# ╔═╡ 251b74a8-8a66-4972-9dfd-8aad6e2576d2
#=╠═╡
frequency_delta_R[frequency_delta_R.p_fwe_time .< 0.05, :]
  ╠═╡ =#

# ╔═╡ f82ecf3e-671c-4edc-88de-d872823a89be
begin
    function plot_paired_pipelines(
        scores, results, measure, before, after;
        ylabel, labels, colors, window,
    )
        predictors = (
            (:word_length, "Word length"),
            (:frequency_zipf, "Word frequency"),
            (:word_surprisal, "Surprisal"),
        )

        figure = Figure(size = (1060, 420), fontsize = 14)
        score_axes = Axis[]
        difference_axes = Axis[]
        bar_positions = Tuple{Axis, Float64, Float64}[]
        score_low, score_high = 0.0, 0.0

        for (col, (predictor, title)) in enumerate(predictors)
            result = results[(measure, before, after, predictor)]

            rows = filter(scores) do row
                row.measure == measure &&
                    row.target == string(predictor) &&
                    row.time in result.time
            end

            before_rows = select(
                rows[rows.pipeline .== before, :],
                :subject, :time, :value => :before,
            )
            after_rows = select(
                rows[rows.pipeline .== after, :],
                :subject, :time, :value => :after,
            )

            paired = innerjoin(before_rows, after_rows; on = [:subject, :time])
            paired.difference = paired.after .- paired.before

            curves = sort(combine(
                groupby(paired, :time),
                :before     => mean => :before,
                :after      => mean => :after,
                :difference => mean => :difference,
            ), :time)

            top = Axis(
                figure[1, col];
                title,
                ylabel = col == 1 ? ylabel : "",
            )
            difference = Axis(
                figure[2, col];
                ylabel = col == 1 ? "Difference" : "",
                xlabel = "Time from fixation onset (s)",
            )

            for ax in (top, difference)
                ax.xgridvisible = false
                ax.ygridvisible = false
                hlines!(ax, [0]; color = :gray75, linewidth = 1)
                vlines!(ax, [0]; color = :gray55, linestyle = :dash, linewidth = 1)
                xlims!(ax, window...)
                hidespines!(ax, :t, :r)
                col > 1 && hideydecorations!(ax)
            end
            hidexdecorations!(top)

            lines!(top, curves.time, curves.before;
                color = colors[1], label = labels[1], linewidth = 2)
            lines!(top, curves.time, curves.after;
                color = colors[2], label = labels[2], linewidth = 2)
            lines!(difference, curves.time, curves.difference;
                color = :black, linewidth = 1.2)

            score_low = min(score_low, minimum(curves.before), minimum(curves.after))
            score_high = max(score_high, maximum(curves.before), maximum(curves.after))

            # Each run of significant samples becomes one bar.
            edges = diff(vcat(0, Int.(result.p_fwe_time .< 0.05), 0))
            half_sample = 0.5 / 256
            for (start, stop) in zip(findall(==(1), edges), findall(==(-1), edges))
                left = result.time[start] - half_sample
                right = result.time[stop - 1] + half_sample
                push!(bar_positions, (top, left, right))
            end

            push!(score_axes, top)
            push!(difference_axes, difference)
        end

        # Reserve the same space for the bars in all three upper panels.
        span = max(score_high - score_low, 0.001)
        bar_y = score_low - 0.09 * span

        for (ax, left, right) in bar_positions
            lines!(ax, [left, right], [bar_y, bar_y]; color = :black, linewidth = 3)
        end

        linkyaxes!(score_axes...)
        linkyaxes!(difference_axes...)
        ylims!(score_axes[1], score_low - 0.16 * span, score_high + 0.05 * span)

        rowsize!(figure.layout, 2, Relative(0.32))
        Legend(figure[0, 1:3], score_axes[1];
            orientation = :horizontal, framevisible = false)

        return figure
    end
end

# ╔═╡ 234922b9-1d41-4f61-b4da-8b68c18c10c0
paired_R_plot = plot_paired_pipelines(
    tfce_scores, paired_results, "b2b_R", "plain", "two_step";
    ylabel = "B2B R",
    labels = ("Plain B2B", "Two-step B2B"),
    colors = ("#009E73", "#CC79A7"),
    window = tfce_window,
)

# ╔═╡ d6fe56fd-9f71-478e-9d3e-d8b5c9650034
paired_ridge_plot = plot_paired_pipelines(
    tfce_scores, paired_results, "decoding_r", "standard", "rerp";
    ylabel = "Decoding r",
    labels = ("Standard decoding", "rERP decoding"),
    colors = ("#0072B2", "#D55E00"),
    window = tfce_window,
)

# ╔═╡ 674e6550-ca76-4d92-a82b-c3c9e613c778
paired_delta_R_plot = plot_paired_pipelines(
    tfce_scores, paired_results, "delta_R", "plain", "two_step";
    ylabel = "B2B ΔR",
    labels = ("Plain B2B", "Two-step B2B"),
    colors = ("#009E73", "#CC79A7"),
    window = tfce_window,
)

# ╔═╡ 6afaddc8-00cf-4d64-88dd-d726168ec950
begin
    function plot_zero_reference(
        inputs, results, window;
        measure = "decoding_r",
        ylabel = "Decoding r",
        pipelines = (
            ("standard", "Standard decoding", "#0072B2"),
            ("rerp", "rERP decoding", "#D55E00"),
        ),
    )

		pipelines = if measure == "decoding_r"
	        (
	            ("standard", "Standard decoding", "#0072B2"),
	            ("rerp", "rERP decoding", "#D55E00"),
	        )
	    else
	        (
	            ("plain", "Plain B2B", "#009E73"),
	            ("two_step", "Two-step B2B", "#CC79A7"),
	        )
	    end

        predictors = (
            (:word_length, "Word length"),
            (:frequency_zipf, "Word frequency"),
            (:word_surprisal, "Surprisal"),
        )

        figure = Figure(size = (1060, 300), fontsize = 14)
        axes = Axis[]
        bar_segments = Tuple{Axis, Int, Float64, Float64}[]
        score_low, score_high = 0.0, 0.0
        half_sample = 0.5 / 256

        for (col, (predictor, title)) in enumerate(predictors)
            ax = Axis(
                figure[1, col];
                title,
                ylabel = col == 1 ? ylabel : "",
                xlabel = "Time from fixation onset (s)",
                xgridvisible = false,
                ygridvisible = false,
            )

            hlines!(ax, [0]; color = :gray75, linewidth = 1)
            vlines!(ax, [0]; color = :gray55, linestyle = :dash, linewidth = 1)
            hidespines!(ax, :t, :r)
            col > 1 && hideydecorations!(ax)
            xlims!(ax, window...)

            for (lane, (pipeline, label, color)) in enumerate(pipelines)
                key = (measure, pipeline, predictor)
                input = inputs[key]
                result = results[key]

                curve = vec(mean(input.D; dims = 1))
                lines!(ax, input.times, curve; color, label, linewidth = 2)
                score_low = min(score_low, minimum(curve))
                score_high = max(score_high, maximum(curve))

                # Turn consecutive significant samples into one bar.
                significant = Int.(result.p_fwe_time .< 0.05)
                edges = diff(vcat(0, significant, 0))
                starts = findall(==(1), edges)
                stops = findall(==(-1), edges) .- 1

                for (first_sample, last_sample) in zip(starts, stops)
                    left = result.time[first_sample] - half_sample
                    right = result.time[last_sample] + half_sample
                    push!(bar_segments, (ax, lane, left, right))
                end
            end

            push!(axes, ax)
        end

        span = max(score_high - score_low, 0.001)
        for (ax, lane, left, right) in bar_segments
            y = score_low - 0.07 * lane * span
            lines!(ax, [left, right], [y, y]; color = :black, linewidth = 3)
        end

        linkyaxes!(axes...)
        ylims!(axes[1], score_low - 0.20 * span, score_high + 0.05 * span)
        Legend(figure[0, 1:3], axes[1];
            orientation = :horizontal, framevisible = false)

        return figure
		
    end
end

# ╔═╡ bd34891e-3a64-4937-bf03-afdc65382682
b2b_R_zero_plot = plot_zero_reference(
    tfce_chance_inputs, chance_results, tfce_window;
    measure = "b2b_R",
    ylabel = "Held-out B2B R"
)

# ╔═╡ 55740b03-1fa5-4ad6-a675-92338df998c6
b2b_S_zero_plot = plot_zero_reference(
    tfce_chance_inputs, chance_results, tfce_window;
    measure = "b2b_S",
    ylabel = "Signed B2B S"
)

# ╔═╡ 44ce14f7-c803-4abb-935e-4688030b5202
ridge_above_zero_plot = plot_zero_reference(
    tfce_chance_inputs, chance_results, tfce_window,
)

# ╔═╡ 72893db4-fe61-49cc-a650-689f5a7afcb2
function plot_zero_stack(
    chance_inputs, chance_results;
    window = (-0.1, 1.0),
    alpha = 0.05,
)
    predictors = (:word_length, :frequency_zipf, :word_surprisal)
    titles = ("Word length", "Word frequency", "Surprisal")

    standard = (key = "standard", label = "Standard decoding", color = "#0072B2")
    rerp = (key = "rerp", label = "rERP decoding", color = "#D55E00")
    plain = (key = "plain", label = "Plain B2B", color = "#009E73")
    two_step = (key = "two_step", label = "Two-step B2B", color = "#CC79A7")

    score_limits = (-0.015, 0.07)
    score_ticks = 0.0:0.02:0.06
    score_bars = (-0.007, -0.012)

    measures = (
        (
            key = "decoding_r", ylabel = "Decoding r",
            pipelines = (standard, rerp),
            limits = score_limits, ticks = score_ticks, bars = score_bars,
        ),
        (
            key = "b2b_R", ylabel = "Held-out B2B R",
            pipelines = (plain, two_step),
            limits = score_limits, ticks = score_ticks, bars = score_bars,
        ),
        (
            key = "b2b_S", ylabel = "Signed B2B S",
            pipelines = (plain, two_step),
            limits = (-0.0008, 0.004), ticks = 0.0:0.001:0.004,
            bars = (-0.00035, -0.00065),
        ),
    )

    x_ticks = (
        [-0.1, 0.0, 0.2, 0.4, 0.6, 0.8, 1.0],
        ["−0.1", "0", "0.2", "0.4", "0.6", "0.8", "1.0"],
    )

    fig = Figure(size = (1200, 700), fontsize = 14)
    Label(
        fig[1, 1:3],
        "ROAMM decoding scores and B2B coefficients relative to zero";
        fontsize = 20,
        font = :bold,
    )

    for (row, measure) in enumerate(measures)
        for (col, predictor) in enumerate(predictors)
            ax = Axis(
                fig[row + 1, col];
                title = row == 1 ? titles[col] : "",
                ylabel = col == 1 ? measure.ylabel : "",
                xticks = x_ticks,
                yticks = measure.ticks,
                xticksvisible = row == 3,
                xticklabelsvisible = row == 3,
                yticksvisible = col == 1,
                yticklabelsvisible = col == 1,
                leftspinevisible = col == 1,
                rightspinevisible = false,
                topspinevisible = false,
                leftspinecolor = "#888888",
                bottomspinecolor = "#888888",
                xgridvisible = false,
                ygridvisible = false,
            )

            xlims!(ax, window...)
            ylims!(ax, measure.limits...)

            vlines!(ax, [0.0];
                color = "#B0B0B0", linestyle = :dash, linewidth = 1)
            hlines!(ax, [0.0]; color = "#C7C7C7", linewidth = 1)

            for (lane, pipeline) in enumerate(measure.pipelines)
                key = (measure.key, pipeline.key, predictor)
                input = chance_inputs[key]
                mean_curve = vec(mean(input.D; dims = 1))

                lines!(ax, input.times, mean_curve;
                    color = pipeline.color, linewidth = 2.1)

                test = sort(chance_results[key], :time)
                times = test.time
                significant = test.p_fwe_time .< alpha

                edges = diff(Int.(vcat(false, significant, false)))
                starts = findall(==(1), edges)
                stops = findall(==(-1), edges) .- 1

                bar_y = measure.bars[lane]
                for (a, b) in zip(starts, stops)
                    left = a == 1 ? first(times) :
                        (times[a - 1] + times[a]) / 2
                    right = b == length(times) ? last(times) :
                        (times[b] + times[b + 1]) / 2

                    lines!(ax, [left, right], [bar_y, bar_y];
                        color = :black, linewidth = 3)
                end
            end
        end
    end

    Label(fig[5, 1:3], "Time from fixation onset (s)")

    pipelines = (standard, rerp, plain, two_step)
    Legend(
        fig[6, 1:3],
        [LineElement(color = p.color, linewidth = 2.1) for p in pipelines],
        [p.label for p in pipelines];
        orientation = :horizontal,
        framevisible = false,
    )

    for row in 2:4
        rowsize!(fig.layout, row, Auto(1))
    end

    colgap!(fig.layout, 36)
    rowgap!(fig.layout, 12)

    return fig
end

# ╔═╡ cbf1184c-02a6-419f-ac24-e732803ec120
md"""
Thin black curves show mean within-participant differences (overlap-corrected minus uncorrected). Black horizontal bars mark time points with TFCE-adjusted \(p < .05\) in the paired comparison.
"""

# ╔═╡ 4997dbe2-d13b-491f-8da1-6c1b40150acf
#=╠═╡
paired_stack = plot_paired_stack(
    tfce_scores, paired_results;
    window = tfce_window,
)
  ╠═╡ =#

# ╔═╡ 860ab3de-e760-4b2c-982a-f223a94194a6
md"""
Black horizontal bars mark time points with TFCE-adjusted \(p < .05\) for each pipeline’s test against zero.
"""

# ╔═╡ 8f851c40-a59e-4cef-a5a1-e110ceffc08a
zero_stack = plot_zero_stack(
    tfce_chance_inputs, chance_results;
    window = tfce_window,
)

# ╔═╡ 564135d0-3729-4720-afe8-2fc769fe0582
function plot_paired_dots(paired_inputs; window)
    predictors = (:word_length, :frequency_zipf, :word_surprisal)
    labels = ["Word length", "Word frequency", "Surprisal"]
    lo, hi = window
    lo_ms, hi_ms = round.(Int, 1000 .* window)

    fig = Figure(size = (760, 360), fontsize = 14)
    ax = Axis(
        fig[1, 1];
        title = "Effect of overlap correction on B2B ΔR ($(lo_ms)–$(hi_ms) ms)",
        xlabel = "Difference in ΔR (two-step B2B − plain B2B)",
        yticks = (1:3, reverse(labels)),
        yticksvisible = false,
        xgridvisible = false,
        ygridvisible = false,
        topspinevisible = false,
        rightspinevisible = false,
        leftspinevisible = false,
    )

    vlines!(ax, [0.0]; color = :gray60, linestyle = :dash, linewidth = 1.2)

    for (i, predictor) in enumerate(predictors)
        input = paired_inputs[("delta_R", "plain", "two_step", predictor)]
        selected = findall(t -> lo <= t <= hi, input.times)
        isempty(selected) && error("No time points in $window for $predictor")

        differences = vec(mean(input.D[:, selected]; dims = 2))
        center = 4 - i
        offsets = 0.18 .* sin.(2.4 .* eachindex(differences))

        dots = scatter!(ax, differences, center .+ offsets;
            color = ("#0072B2", 0.55), markersize = 8)

        diamond = scatter!(ax, [mean(differences)], [center];
            marker = :diamond, color = :black, markersize = 13,
            strokecolor = :white, strokewidth = 1.2)

        if i == 1
            Legend(fig[2, 1], [dots, diamond], ["Participant", "Group mean"];
                orientation = :horizontal, framevisible = false)
        end
    end

    ylims!(ax, 0.55, 3.45)
    return fig
end

# ╔═╡ 68cb221f-d96f-415e-8877-a100f47575c3
paired_dots = plot_paired_dots(
    tfce_paired_inputs;
    window = (0.15, 0.35),  # Example window in seconds
)

# ╔═╡ 7342f7a6-a569-4928-8c86-07876796d073
function plot_score_heatmap(chance_inputs; measure = "decoding_r")
    predictors = (:word_length, :frequency_zipf, :word_surprisal)
    titles = ("Word length", "Word frequency", "Surprisal")

    if measure == "decoding_r"
        pipelines = ("standard", "rerp")
        labels = ("Standard decoding", "rERP decoding")
        score_label = "Decoding r"
    elseif measure == "b2b_S"
        pipelines = ("plain", "two_step")
        labels = ("Plain B2B", "Two-step B2B")
        score_label = "Signed B2B S"
    else
        error("Choose measure = \"decoding_r\" or \"b2b_S\".")
    end

    inputs = [
        chance_inputs[(measure, pipeline, predictor)]
        for pipeline in pipelines, predictor in predictors
    ]

    # Keep the same participants in the same order in all six panels.
    subjects = sort(reduce(intersect, [input.subjects for input in vec(inputs)]))
    panels = map(inputs) do input
        subject_index = Dict(s => i for (i, s) in enumerate(input.subjects))
        rows = [subject_index[s] for s in subjects]
        input.D[rows, :]
    end

    # Share a zero-centred colour scale across all six panels.
    limit = maximum(maximum(abs, panel) for panel in panels)
    use_log = measure == "b2b_S"
    signed_log(x) = sign(x) * log10(1 + abs(x) / 0.001)
    colour_transform = use_log ? signed_log : identity
    colour_limit = colour_transform(limit)

    fig = Figure(size = (1100, 560), fontsize = 14)
    Label(fig[0, 1:3], "$(score_label) across participants"; font = :bold)

    for row in 1:2, col in 1:3
        input = inputs[row, col]

        ax = Axis(
            fig[row, col];
            title = row == 1 ? titles[col] : "",
            ylabel = col == 1 ? "$(labels[row])\nParticipant index" : "",
            xticklabelsvisible = row == 2,
            xticksvisible = row == 2,
            yticklabelsvisible = col == 1,
            yticksvisible = col == 1,
            xgridvisible = false,
            ygridvisible = false,
        )

        colours = permutedims(colour_transform.(panels[row, col]))
        hm = heatmap!(
            ax, input.times, 1:length(subjects), colours;
            colormap = :balance,
            colorrange = (-colour_limit, colour_limit),
        )

        vlines!(ax, [0.0]; color = :gray45, linestyle = :dash)

        if row == 1 && col == 3
            if use_log
                raw_ticks = [-0.02, -0.005, -0.001, 0.0, 0.001, 0.005, 0.02]
                raw_ticks = filter(x -> abs(x) <= limit, raw_ticks)

                Colorbar(
                    fig[1:2, 4], hm;
                    label = "Signed B2B S (signed log scale)",
                    ticks = (signed_log.(raw_ticks), string.(raw_ticks)),
                )
            else
                Colorbar(fig[1:2, 4], hm; label = score_label)
            end
        end
    end

    Label(fig[3, 1:3], "Time from fixation onset (s)")
    return fig
end

# ╔═╡ 2a79ca0e-6581-4480-85eb-3ab47c7a2551
decoding_heatmap = plot_score_heatmap(tfce_chance_inputs; measure = "decoding_r")

# ╔═╡ 378465f1-a366-40d2-bb4e-8f0baef20069
b2b_S_heatmap = plot_score_heatmap(tfce_chance_inputs; measure = "b2b_S")

# ╔═╡ 16523daa-8f17-4ecd-b51a-de615bcebc34
function plot_roamm_comparisons(
    chance_inputs, chance_results, paired_inputs, paired_results;
    window = (-0.5, 1.0),
    alpha = 0.05,
)
    predictors = (:word_length, :frequency_zipf, :word_surprisal)
    titles = ("Word length", "Word frequency", "Surprisal")

    blue, orange = "#0072B2", "#D55E00"
    green, pink = "#009E73", "#CC79A7"

    comparisons = (
        (measure = "decoding_r", before = "standard", after = "rerp",
         ylabel = "Decoding r", colors = (blue, orange)),
        (measure = "b2b_S", before = "plain", after = "two_step",
         ylabel = "Signed B2B S", colors = (green, pink)),
        (measure = "delta_R", before = "plain", after = "two_step",
         ylabel = "B2B ΔR", colors = (green, pink)),
    )

    lo, hi = window
    x_ticks = (
    -0.5:0.25:1.0,
    ["−0.5", "−0.25", "0", "0.25", "0.5", "0.75", "1"],
)

    function panel_data(comparison, predictor)
        before_key = (comparison.measure, comparison.before, predictor)
        after_key = (comparison.measure, comparison.after, predictor)
        paired_key = (
            comparison.measure, comparison.before, comparison.after, predictor,
        )

        inputs = (
            chance_inputs[before_key],
            chance_inputs[after_key],
            paired_inputs[paired_key],
        )

        return (
            times = map(input -> input.times, inputs),
            curves = map(input -> vec(mean(input.D; dims = 1)), inputs),
            tests = (
                chance_results[before_key],
                chance_results[after_key],
                paired_results[paired_key],
            ),
        )
    end

    function draw_tfce_bars!(ax, result, y, color)
        test = sort(result, :time)
        times = test.time
        significant = test.p_fwe_time .< alpha

        edges = diff(Int.(vcat(false, significant, false)))
        starts = findall(==(1), edges)
        stops = findall(==(-1), edges) .- 1

        for (a, b) in zip(starts, stops)
            left = a == 1 ? first(times) : (times[a - 1] + times[a]) / 2
            right = b == length(times) ? last(times) : (times[b] + times[b + 1]) / 2
            lines!(ax, [left, right], [y, y]; color = color, linewidth = 3)
        end
    end

    panels = [
        panel_data(comparison, predictor)
        for comparison in comparisons, predictor in predictors
    ]

    fig = Figure(size = (1200, 750), fontsize = 14)
    Label(
        fig[1, 1:3], "Effect of overlap correction on ROAMM decoding and B2B";
        fontsize = 20, font = :bold,
    )

    for (row, comparison) in enumerate(comparisons)
        # Share limits for r and ΔR. Give S its own scale.
        scale_panels = row == 2 ? panels[2, :] : panels[[1, 3], :]
        y_min = min(0.0, minimum(minimum(v) for p in scale_panels for v in p.curves))
        y_max = max(0.0, maximum(maximum(v) for p in scale_panels for v in p.curves))
        span = max(y_max - y_min, eps(Float64))

        bar_y = y_min .- (0.06, 0.13, 0.20) .* span
        colors = (comparison.colors..., :black)
        bottom_row = row == length(comparisons)

        for col in eachindex(predictors)
            panel = panels[row, col]
            ax = Axis(
                fig[row + 1, col];
                title = row == 1 ? titles[col] : "",
                ylabel = col == 1 ? comparison.ylabel : "",
                xticks = x_ticks,
                xticksvisible = bottom_row,
                xticklabelsvisible = bottom_row,
                yticksvisible = col == 1,
                yticklabelsvisible = col == 1,
                leftspinevisible = col == 1,
                rightspinevisible = false,
                topspinevisible = false,
                leftspinecolor = "#888888",
                bottomspinecolor = "#888888",
                xgridvisible = false,
                ygridvisible = false,
            )

            xlims!(ax, lo, hi)
            ylims!(ax, y_min - 0.26 * span, y_max + 0.06 * span)
            vlines!(ax, [0.0]; color = "#B0B0B0", linestyle = :dash, linewidth = 1)
            hlines!(ax, [0.0]; color = "#C7C7C7", linewidth = 1)

            for i in 1:3
                lines!(ax, panel.times[i], panel.curves[i];
                    color = colors[i], linewidth = i == 3 ? 1.4 : 2.1)
                draw_tfce_bars!(ax, panel.tests[i], bar_y[i], colors[i])
            end
        end
    end

    Label(fig[5, 1:3], "Time from fixation onset (s)")

    Legend(
        fig[6, 1:3],
        [LineElement(color = c, linewidth = 2)
         for c in (blue, orange, green, pink, :black)],
        ["Standard decoding", "rERP decoding", "Plain B2B",
         "Two-step B2B", "Corrected − uncorrected"];
        orientation = :horizontal,
        framevisible = false,
    )

    for row in 2:4
        rowsize!(fig.layout, row, Auto(1))
    end

    colgap!(fig.layout, 44)
    rowgap!(fig.layout, 12)
    return fig
end

# ╔═╡ 28581c6a-46da-4d45-8d1e-e65e76b92d08
roamm_comparison_figure = plot_roamm_comparisons(
    tfce_chance_inputs, chance_results,
    tfce_paired_inputs, paired_results;
    window = tfce_window,
)

# ╔═╡ 80c81808-754d-44b8-80fc-92ee481a1545
# ╠═╡ disabled = true
#=╠═╡
let
    result = sort(
        paired_results[("decoding_r", "standard", "rerp", :frequency_zipf)],
        :time,
    )
    significant = result.p_fwe_time .< 0.05
    edges = diff(Int.(vcat(false, significant, false)))
    starts = findall(==(1), edges)
    stops = findall(==(-1), edges) .- 1

    DataFrame(
        start_ms = 1000 .* result.time[starts],
        end_ms = 1000 .* result.time[stops],
        min_p_fwe_time = [
            minimum(result.p_fwe_time[a:b]) for (a, b) in zip(starts, stops)
        ],
    )
end
  ╠═╡ =#

# ╔═╡ 66c64833-64da-4ff1-8eae-e1e4830acdc4
roamm_significance_table = let
    measures = ("decoding_r", "b2b_S", "delta_R")
    rows = NamedTuple[]

    function add_intervals!(result, measure, predictor, comparison)
        result = sort(result, :time)
        significant = result.p_fwe_time .< 0.05

        labels = (;
            measure,
            predictor = string(predictor),
            comparison,
        )

        if !any(significant)
            push!(rows, (;
                labels..., significant = false,
                start_ms = missing, end_ms = missing,
                min_p_fwe_time = missing,
            ))
            return
        end

        edges = diff(Int.(vcat(false, significant, false)))
        starts = findall(==(1), edges)
        stops = findall(==(-1), edges) .- 1

        for (a, b) in zip(starts, stops)
            push!(rows, (;
                labels..., significant = true,
                start_ms = 1000 * result.time[a],
                end_ms = 1000 * result.time[b],
                min_p_fwe_time = minimum(result.p_fwe_time[a:b]),
            ))
        end
    end

    for ((measure, before, after, predictor), result) in paired_results
        measure in measures || continue
        add_intervals!(result, measure, predictor, "$after − $before")
    end

    
    for ((measure, pipeline, predictor), result) in chance_results
    	measure in measures && measure != "abs_S" || continue
    	add_intervals!(result, measure, predictor, "$pipeline vs 0")
	end

    sort(DataFrame(rows), [:measure, :predictor, :comparison, :start_ms])
end

# ╔═╡ 5245fc13-dc06-4d67-b5fa-dab99fb742ee
begin
    using Printf

    let
        output_path = joinpath(@__DIR__, "roamm_tfce.tex")

        measure_labels = Dict(
            "decoding_r" => raw"Decoding $r$",
            "b2b_S"      => raw"Signed $S$",
            "delta_R"    => raw"$\Delta R$",
        )
        predictor_labels = Dict(
            "word_length"    => "Word length",
            "frequency_zipf" => "Zipf frequency",
            "word_surprisal" => "Surprisal",
        )
        pipeline_labels = Dict(
            "rerp"     => "rERP",
            "standard" => "Standard",
            "plain"    => "Plain B2B",
            "two_step" => "Two-step B2B",
        )

        open(output_path, "w") do io
            println(io, raw"""
            \begingroup
            \small
            \begin{longtable}{@{}lllrrr@{}}
            \caption{Significant intervals in the ROAMM TFCE analyses.
            Times are in milliseconds relative to fixation onset.
            The reported $p$ value is the smallest time-corrected value
            within each interval. Dashes indicate no significant samples.}
            \label{tab:roamm-tfce}\\
            \toprule
            Outcome & Predictor & Comparison & Start & End & Min.\ $p$ \\
            \midrule
            \endfirsthead
            \toprule
            Outcome & Predictor & Comparison & Start & End & Min.\ $p$ \\
            \midrule
            \endhead
            \bottomrule
            \endlastfoot
            """)

            for row in eachrow(roamm_significance_table)
                haskey(measure_labels, row.measure) || continue

                comparison = replace(row.comparison, pipeline_labels...)
                comparison = replace(comparison, "−" => raw"\ensuremath{-}")

                start_ms = ismissing(row.start_ms) ? "---" : string(round(Int, row.start_ms))
                end_ms = ismissing(row.end_ms) ? "---" : string(round(Int, row.end_ms))
                p_value = ismissing(row.min_p_fwe_time) ? "---" :
          Printf.format(Printf.Format("%.5f"), row.min_p_fwe_time)

                fields = (
                    measure_labels[row.measure],
                    predictor_labels[row.predictor],
                    comparison,
                    start_ms,
                    end_ms,
                    p_value,
                )
                println(io, join(fields, " & "), " ", '\\', '\\')
            end

            println(io, raw"\end{longtable}")
            println(io, raw"\endgroup")
        end

        output_path
    end
end

# ╔═╡ ab2b7cde-d627-4531-9411-d55158e4424a
combine(
    groupby(roamm_significance_table, [:measure, :predictor, :comparison]),
    :significant => any => :any_significant,
    :significant => sum => :n_intervals,
)

# ╔═╡ 9232ff76-6b27-4a4b-bd3e-23a1e9a7eb12
# ╠═╡ disabled = true
#=╠═╡
save("stats.svg", roamm_comparison_figure)
  ╠═╡ =#

# ╔═╡ 19571abb-07fb-494d-a011-79ddd78bcabd
# ╠═╡ disabled = true
#=╠═╡
function plot_paired_stack(
    scores, paired_results;
    window = (-0.1, 1.0),
    alpha = 0.05,
)
	score_ylims = (-0.01, 0.07)
	difference_ylims = (-0.023, 0.01)
	ymin, ymax = difference_ylims
	bar_y = ymin + 0.05 * (ymax - ymin)
    predictors = (:word_length, :frequency_zipf, :word_surprisal)
    titles = ("Word length", "Word frequency", "Surprisal")

    blue, orange = "#0072B2", "#D55E00"
	green, pink = "#009E73", "#CC79A7"
	axis_gray = "#777777"
	text_gray = "#222222"

    comparisons = (
        (measure = "decoding_r", before = "standard", after = "rerp",
         ylabel = "Decoding r", colors = (blue, orange)),
        (measure = "b2b_R", before = "plain", after = "two_step",
         ylabel = "B2B R", colors = (green, pink)),
        (measure = "delta_R", before = "plain", after = "two_step",
         ylabel = "B2B ΔR", colors = (green, pink)),
    )

    lo, hi = window
    fig = Figure(size = (1100, 860), fontsize = 14)

    Legend(
        fig[0, 1:3],
        [LineElement(color = color, linewidth = 2) for color in
         (blue, orange, green, pink)],
        ["Standard decoding", "rERP decoding", "Plain B2B", "Two-step B2B"];
        orientation = :horizontal,
        framevisible = false,
        labelcolor = text_gray,
    )

    axis_style = (
        topspinevisible = false,
        rightspinevisible = false,
        leftspinecolor = axis_gray,
        bottomspinecolor = axis_gray,
        spinewidth = 0.8,
        xgridvisible = false,
        ygridvisible = false,
        xticks = ( [-0.1, 0.0, 0.2, 0.4, 0.6, 0.8, 1.0],
    ["−0.1", "0", "0.2", "0.4", "0.6", "0.8", "1.0"],
),
        yticks = WilkinsonTicks(3),
        xticksize = 3,
        yticksize = 3,
        xtickcolor = axis_gray,
        ytickcolor = axis_gray,
        xticklabelcolor = text_gray,
        yticklabelcolor = text_gray,
        ylabelcolor = text_gray,
    )

    for (block, comparison) in enumerate(comparisons)
        score_row = 2 * block - 1
        diff_row = score_row + 1
        bottom_block = block == length(comparisons)

        curves = map(predictors) do predictor
            rows = filter(scores) do row
                row.measure == comparison.measure &&
                    row.target == string(predictor) &&
                    lo <= row.time <= hi
            end

            before = select(rows[rows.pipeline .== comparison.before, :],
                :subject, :time, :value => :before)
            after = select(rows[rows.pipeline .== comparison.after, :],
                :subject, :time, :value => :after)

            paired = innerjoin(before, after; on = [:subject, :time])
            paired.difference = paired.after .- paired.before

            summary = combine(
                groupby(paired, :time),
                :before => mean => :mean_before,
                :after => mean => :mean_after,
                :difference => mean => :mean_difference,
            )
            sort!(summary, :time)
        end

        score_min = min(0.0, minimum(
            min(minimum(c.mean_before), minimum(c.mean_after)) for c in curves
        ))
        score_max = max(0.0, maximum(
            max(maximum(c.mean_before), maximum(c.mean_after)) for c in curves
        ))
        score_span = max(score_max - score_min, eps(Float64))

        diff_min = min(0.0, minimum(minimum(c.mean_difference) for c in curves))
        diff_max = max(0.0, maximum(maximum(c.mean_difference) for c in curves))
        diff_span = max(diff_max - diff_min, eps(Float64))
        #bar_y = diff_min - 0.12 * diff_span

        for (col, predictor) in enumerate(predictors)
            curve = curves[col]
            left_column = col == 1

            score_ax = Axis(
                fig[score_row, col];
                axis_style...,
                title = block == 1 ? titles[col] : "",
                ylabel = left_column ? comparison.ylabel : "",
                leftspinevisible = left_column,
                yticksvisible = left_column,
                yticklabelsvisible = left_column,
                xticksvisible = false,
                xticklabelsvisible = false,
            )

            diff_ax = Axis(
                fig[diff_row, col];
                axis_style...,
                ylabel = left_column ? "Difference" : "",
                leftspinevisible = left_column,
                yticksvisible = left_column,
                yticklabelsvisible = left_column,
                xticksvisible = bottom_block,
                xticklabelsvisible = bottom_block,
            )

            for ax in (score_ax, diff_ax)
                vlines!(ax, [0.0]; color = "#B0B0B0", linestyle = :dash,
                    linewidth = 0.9)
                hlines!(ax, [0.0]; color = "#C7C7C7", linewidth = 0.8)
                xlims!(ax, lo, hi)
            end

            ylims!(score_ax, score_ylims...)
			ylims!(diff_ax, difference_ylims...)

			score_ax.yticks = 0.0:0.02:0.06
			diff_ax.yticks = -0.02:0.01:0.01

            lines!(score_ax, curve.time, curve.mean_before;
                color = comparison.colors[1], linewidth = 1.8)
            lines!(score_ax, curve.time, curve.mean_after;
                color = comparison.colors[2], linewidth = 1.8)
            lines!(diff_ax, curve.time, curve.mean_difference;
                color = :black, linewidth = 1.2)

            key = (comparison.measure, comparison.before, comparison.after, predictor)
            test = sort(paired_results[key], :time)
            times = test.time
            significant = test.p_fwe_time .< alpha

            edges = diff(Int.(vcat(false, significant, false)))
            starts = findall(==(1), edges)
            stops = findall(==(-1), edges) .- 1

            for (a, b) in zip(starts, stops)
                left = a == 1 ? first(times) : (times[a - 1] + times[a]) / 2
                right = b == length(times) ? last(times) : (times[b] + times[b + 1]) / 2

                lines!(diff_ax, [left, right], [bar_y, bar_y];
                    color = :black, linewidth = 5)
            end
        end
    end

    Label(fig[7, 1:3], "Time from fixation onset (s)"; color = text_gray)

	colgap!(fig.layout, 36)
	rowgap!(fig.layout, 8)
	
	for gap in (2, 4, 6)
	    rowgap!(fig.layout, gap, 5)
	end
	
	for gap in (3, 5)
	    rowgap!(fig.layout, gap, 24)
	end

    return fig
end
  ╠═╡ =#

# ╔═╡ 3b92aa51-4698-4c98-987f-a35e3a4a721e
#=╠═╡
function plot_paired_stack(
    scores, paired_results;
    window = (-0.5, 1.0),
    alpha = 0.05,
)
    predictors = (:word_length, :frequency_zipf, :word_surprisal)
    titles = ("Word length", "Word frequency", "Surprisal")

    blue, orange = "#0072B2", "#D55E00"
    green, pink = "#009E73", "#CC79A7"

    comparisons = (
        (measure = "decoding_r", before = "standard", after = "rerp",
         ylabel = "Decoding r", colors = (blue, orange)),
        (measure = "b2b_R", before = "plain", after = "two_step",
         ylabel = "B2B R", colors = (green, pink)),
        (measure = "delta_R", before = "plain", after = "two_step",
         ylabel = "B2B ΔR", colors = (green, pink)),
    )

    lo, hi = window
    y_min, y_max = -0.025, 0.07
    bar_y = y_min + 0.05 * (y_max - y_min)
    x_ticks = (
        [-0.1, 0.0, 0.2, 0.4, 0.6, 0.8, 1.0],
        ["−0.1", "0", "0.2", "0.4", "0.6", "0.8", "1.0"],
    )

    fig = Figure(size = (1200, 700), fontsize = 14)

    Label(
        fig[1, 1:3],
        "Effect of overlap correction on ROAMM decoding scores";
        fontsize = 20,
        font = :bold,
    )

    for (row, comparison) in enumerate(comparisons)
        for (col, predictor) in enumerate(predictors)
            rows = filter(scores) do item
                item.measure == comparison.measure &&
                    item.target == string(predictor) &&
                    lo <= item.time <= hi
            end

            before = select(
                rows[rows.pipeline .== comparison.before, :],
                :subject, :time, :value => :before,
            )
            after = select(
                rows[rows.pipeline .== comparison.after, :],
                :subject, :time, :value => :after,
            )

            paired = innerjoin(before, after; on = [:subject, :time])
            paired.difference = paired.after .- paired.before

            curve = combine(
                groupby(paired, :time),
                :before => mean => :mean_before,
                :after => mean => :mean_after,
                :difference => mean => :mean_difference,
            )
            sort!(curve, :time)

            ax = Axis(
                fig[row + 1, col];
                title = row == 1 ? titles[col] : "",
                ylabel = col == 1 ? comparison.ylabel : "",
                xticks = x_ticks,
                yticks = -0.02:0.02:0.06,
                xticksvisible = row == 3,
                xticklabelsvisible = row == 3,
                yticksvisible = col == 1,
                yticklabelsvisible = col == 1,
                leftspinevisible = col == 1,
                rightspinevisible = false,
                topspinevisible = false,
                leftspinecolor = "#888888",
                bottomspinecolor = "#888888",
                xgridvisible = false,
                ygridvisible = false,
            )

            xlims!(ax, lo, hi)
            ylims!(ax, y_min, y_max)

            vlines!(ax, [0.0];
                color = "#B0B0B0", linestyle = :dash, linewidth = 1)
            hlines!(ax, [0.0]; color = "#C7C7C7", linewidth = 1)

            lines!(ax, curve.time, curve.mean_before;
                color = comparison.colors[1], linewidth = 2.1)
            lines!(ax, curve.time, curve.mean_after;
                color = comparison.colors[2], linewidth = 2.1)
            lines!(ax, curve.time, curve.mean_difference;
                color = :black, linewidth = 1.4)

            key = (comparison.measure, comparison.before, comparison.after, predictor)
            test = sort(paired_results[key], :time)
            times = test.time
            significant = test.p_fwe_time .< alpha

            edges = diff(Int.(vcat(false, significant, false)))
            starts = findall(==(1), edges)
            stops = findall(==(-1), edges) .- 1

            for (first_idx, last_idx) in zip(starts, stops)
                left = first_idx == 1 ? first(times) :
                    (times[first_idx - 1] + times[first_idx]) / 2
                right = last_idx == length(times) ? last(times) :
                    (times[last_idx] + times[last_idx + 1]) / 2

                lines!(ax, [left, right], [bar_y, bar_y];
                    color = :black, linewidth = 3)
            end
        end
    end

    Label(fig[5, 1:3], "Time from fixation onset (s)")

    Legend(
        fig[6, 1:3],
        [
            LineElement(color = blue, linewidth = 2.1),
            LineElement(color = orange, linewidth = 2.1),
            LineElement(color = green, linewidth = 2.1),
            LineElement(color = pink, linewidth = 2.1),
            LineElement(color = :black, linewidth = 1.4),
        ],
        [
            "Standard decoding",
            "rERP decoding",
            "Plain B2B",
            "Two-step B2B",
            "Corrected − uncorrected",
        ];
        orientation = :horizontal,
        framevisible = false,
    )

    for row in 2:4
        rowsize!(fig.layout, row, Auto(1))
    end

    colgap!(fig.layout, 36)
    rowgap!(fig.layout, 12)

    return fig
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
# ╟─a0d106e9-10f8-4cf5-9ca7-99e152bb0fda
# ╟─f0425caa-f0fb-4295-b3c9-c1b8d7452b69
# ╠═3df1b304-d64b-436c-add0-a33259862549
# ╟─0a036606-e5ac-4ce3-b5bc-faa87b3b9660
# ╟─ab167e04-59dc-4dbe-a878-eb1b74b9d8ce
# ╟─0f768365-ca6d-4c1a-916a-de388db3599e
# ╠═97763faf-4c58-49ce-8f1e-766b764f0886
# ╠═251b74a8-8a66-4972-9dfd-8aad6e2576d2
# ╟─f82ecf3e-671c-4edc-88de-d872823a89be
# ╟─234922b9-1d41-4f61-b4da-8b68c18c10c0
# ╟─d6fe56fd-9f71-478e-9d3e-d8b5c9650034
# ╟─674e6550-ca76-4d92-a82b-c3c9e613c778
# ╟─6afaddc8-00cf-4d64-88dd-d726168ec950
# ╟─bd34891e-3a64-4937-bf03-afdc65382682
# ╟─55740b03-1fa5-4ad6-a675-92338df998c6
# ╟─44ce14f7-c803-4abb-935e-4688030b5202
# ╟─19571abb-07fb-494d-a011-79ddd78bcabd
# ╟─3b92aa51-4698-4c98-987f-a35e3a4a721e
# ╟─72893db4-fe61-49cc-a650-689f5a7afcb2
# ╟─cbf1184c-02a6-419f-ac24-e732803ec120
# ╟─4997dbe2-d13b-491f-8da1-6c1b40150acf
# ╟─860ab3de-e760-4b2c-982a-f223a94194a6
# ╟─8f851c40-a59e-4cef-a5a1-e110ceffc08a
# ╟─564135d0-3729-4720-afe8-2fc769fe0582
# ╟─68cb221f-d96f-415e-8877-a100f47575c3
# ╟─7342f7a6-a569-4928-8c86-07876796d073
# ╟─2a79ca0e-6581-4480-85eb-3ab47c7a2551
# ╟─378465f1-a366-40d2-bb4e-8f0baef20069
# ╠═16523daa-8f17-4ecd-b51a-de615bcebc34
# ╠═28581c6a-46da-4d45-8d1e-e65e76b92d08
# ╠═80c81808-754d-44b8-80fc-92ee481a1545
# ╠═5245fc13-dc06-4d67-b5fa-dab99fb742ee
# ╠═66c64833-64da-4ff1-8eae-e1e4830acdc4
# ╠═ab2b7cde-d627-4531-9411-d55158e4424a
# ╠═9232ff76-6b27-4a4b-bd3e-23a1e9a7eb12
