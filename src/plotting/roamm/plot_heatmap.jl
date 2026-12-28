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