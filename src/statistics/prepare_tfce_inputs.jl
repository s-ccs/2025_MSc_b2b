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

function prepare_tfce_inputs(
    scores;
    window = (-0.5, 1.0),
    predictors = (:word_length, :frequency_zipf, :word_surprisal),
)
    comparisons = (
        ("decoding_r", "standard", "rerp"),
        ("b2b_S", "plain", "two_step"),
        ("delta_R", "plain", "two_step"),
    )

    # Match participants across all pipelines
    subject_sets = [
        Set(scores.subject[
            (scores.measure .== measure) .&
            (scores.pipeline .== pipeline)
        ])
        for (measure, before, after) in comparisons
        for pipeline in (before, after)
    ]

    subjects = intersect(subject_sets...)
    matched = filter(:subject => in(subjects), scores)

    # Against-zero tests
    chance = Dict(
        (measure, pipeline, predictor) =>
            scores_by_subject_and_time(
                select_tfce_scores(
                    matched, measure, pipeline, predictor, window,
                )
            )
        for (measure, before, after) in comparisons
        for pipeline in (before, after)
        for predictor in predictors
    )

    # Paired comparisons
    paired = Dict(
        (measure, before, after, predictor) =>
            paired_score_matrix(
                matched, measure, before, after, predictor, window,
            )
        for (measure, before, after) in comparisons
        for predictor in predictors
    )

    return (; chance, paired)
end