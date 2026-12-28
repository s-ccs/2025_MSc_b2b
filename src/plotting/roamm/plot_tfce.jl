function plot_roamm_tfce(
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