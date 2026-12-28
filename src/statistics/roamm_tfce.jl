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



function significant_intervals(result; alpha = 0.05)
    result = sort(result, :time)
    significant = result.p_fwe_time .< alpha

    # Identify consecutive significant time points
    edges = diff(Int.(vcat(false, significant, false)))
    starts = findall(==(1), edges)
    stops = findall(==(-1), edges) .- 1

    return DataFrame(
        start_ms = 1000 .* result.time[starts],
        end_ms = 1000 .* result.time[stops],
        min_p_fwe_time = [
            minimum(result.p_fwe_time[a:b])
            for (a, b) in zip(starts, stops)
        ],
    )
end


# ------------------------------------------------------------------
# Summarise TFCE results
# ------------------------------------------------------------------

function roamm_significance_table(
    chance_results,
    paired_results;
    measures = ("decoding_r", "b2b_S", "delta_R"),
    alpha = 0.05,
)
    rows = NamedTuple[]

    function add_intervals!(result, measure, predictor, comparison)
        intervals = significant_intervals(result; alpha = alpha)

        labels = (;
            measure,
            predictor = string(predictor),
            comparison,
        )

        if isempty(intervals)
            push!(rows, (;
                labels...,
                significant = false,
                start_ms = missing,
                end_ms = missing,
                min_p_fwe_time = missing,
            ))
        else
            for interval in eachrow(intervals)
                push!(rows, (;
                    labels...,
                    significant = true,
                    start_ms = interval.start_ms,
                    end_ms = interval.end_ms,
                    min_p_fwe_time = interval.min_p_fwe_time,
                ))
            end
        end
    end

    # Against-zero tests
    for ((measure, pipeline, predictor), result) in chance_results
        measure in measures && measure != "abs_S" || continue

        add_intervals!(
            result, measure, predictor,
            "$pipeline vs 0",
        )
    end

    # Paired pipeline comparisons
    for ((measure, before, after, predictor), result) in paired_results
        measure in measures || continue

        add_intervals!(
            result, measure, predictor,
            "$after − $before",
        )
    end

    return sort(
        DataFrame(rows),
        [:measure, :predictor, :comparison, :start_ms],
    )
end
