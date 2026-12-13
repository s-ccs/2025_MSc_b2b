function _b2b_target_mask(scores::AbstractDataFrame, target::Symbol)
    :coefname in propertynames(scores) || error("`scores` must contain :coefname.")
    coefnames = string.(scores.coefname)

    term = if target == :continuous
        "continuous"
    elseif target in (:condition, :condition_num)
        "condition"
    else
        error("`target` must be :condition, :condition_num, or :continuous.")
    end

    mask = occursin.(term, coefnames)
    any(mask) || error(
        "No rows found for target = $target. Available coefnames: $(unique(coefnames))",
    )
    return mask
end

function _b2b_get_curve(
    scores::AbstractDataFrame,
    case_name::AbstractString;
    score_col,
    sfreq,
)
    case_mask = string.(scores.case) .== case_name
    any(case_mask) || error("No rows found for case = \"$case_name\".")

    time = if :time in propertynames(scores)
        Float64.(scores[case_mask, :time])
    elseif :timepoint in propertynames(scores)
        (Float64.(scores[case_mask, :timepoint]) .- 1) ./ sfreq
    else
        error("`scores` must contain either :time or :timepoint.")
    end

    values = Float64.(scores[case_mask, score_col])
    order = sortperm(time)
    return (time = time[order], values = values[order])
end

function _b2b_trim_curve(curve, x_window)
    x_min, x_max = x_window
    keep = (x_min .<= curve.time) .& (curve.time .<= x_max)
    return (time = curve.time[keep], values = curve.values[keep])
end

function _b2b_effect_window(cfg, target::Symbol; threshold::Real = 0.20)
    waveform, label = if target in (:condition, :condition_num)
        (
            cfg.β_condition .* UnfoldSim.n170(; sfreq = cfg.sfreq),
            "Ground-truth N170 timing",
        )
    elseif target == :continuous
        (
            cfg.β_continuous .* UnfoldSim.p300(; sfreq = cfg.sfreq),
            "Ground-truth P300 timing",
        )
    else
        error("`target` must be :condition, :condition_num, or :continuous.")
    end

    amplitude = abs.(Float64.(waveform))
    peak = maximum(amplitude)
    peak > 0 || error("Ground-truth target effect has zero amplitude.")

    times = (0:(length(waveform) - 1)) ./ cfg.sfreq
    keep = amplitude .>= threshold * peak
    any(keep) || error("No waveform samples passed threshold = $threshold.")

    start, stop = extrema(times[keep])
    return (start = start, stop = stop, label = label)
end

function _b2b_xticks(x_window)
    x_min, x_max = x_window
    values = collect(ceil(Int, 10 * x_min):floor(Int, 10 * x_max)) ./ 10
    labels = [iszero(value) ? "0" : string(value) for value in values]
    return values, labels
end

function _b2b_y_limits(values)
    finite_values = filter(isfinite, values)
    isempty(finite_values) && error("No finite B2B values in the plotting window.")

    data_min, data_max = extrema(finite_values)
    y_min, y_max = min(0.0, data_min), max(0.0, data_max)
    span = y_max - y_min
    padding = iszero(span) ? 0.1 : 0.06 * span

    return (y_min - padding, y_max + padding)
end

function b2b_shared_y_window(
    datasets...;
    target::Symbol,
    x_window = (-0.1, 0.6),
    score_col::Symbol = :estimate_signed,
)
    values = Float64[]

    for (scores, cfg) in datasets
        target_scores = scores[_b2b_target_mask(scores, target), :]

        for case_name in ("clean", "overlap", "confound", "both")
            curve = _b2b_get_curve(
                target_scores,
                case_name;
                score_col,
                sfreq = cfg.sfreq,
            )
            append!(values, _b2b_trim_curve(curve, x_window).values)
        end
    end

    return _b2b_y_limits(values)
end

function plot_b2b_grid(
    scores::AbstractDataFrame,
    cfg;
    target::Symbol,
    score_col::Symbol = :estimate_signed,
    x_window = (-0.1, 0.6),
    y_window = nothing,
    timing_threshold::Real = 0.20,
    show_timing_window::Bool = true,
    timing_window_cases = ("overlap", "confound"),
)
    columns = propertynames(scores)
    :case in columns || error("`scores` must contain :case.")
    score_col in columns || error(
        "`scores` must contain the B2B column $score_col. Available columns: $columns",
    )

    target_scores = scores[_b2b_target_mask(scores, target), :]
    x_limits = (Float64(x_window[1]), Float64(x_window[2]))
    x_ticks = _b2b_xticks(x_limits)
    figure_title = target in (:condition, :condition_num) ? "Condition B2B" : "Continuous B2B"
    timing = show_timing_window ?
        _b2b_effect_window(cfg, target; threshold = timing_threshold) : nothing

    cases = ("clean", "overlap", "confound", "both")
    curves = Dict(
        case_name => _b2b_trim_curve(
            _b2b_get_curve(target_scores, case_name; score_col, sfreq = cfg.sfreq),
            x_limits,
        )
        for case_name in cases
    )

    y_limits = if isnothing(y_window)
        _b2b_y_limits(vcat((curves[case_name].values for case_name in cases)...))
    else
        y_min, y_max = y_window
        (isfinite(y_min) && isfinite(y_max) && y_min < y_max) ||
            error("`y_window` must contain two finite, increasing limits.")
        (Float64(y_min), Float64(y_max))
    end

    styles = Dict(
        "clean"    => (color = :dodgerblue,  linestyle = :solid, linewidth = 2.6),
        "overlap"  => (color = :darkorange, linestyle = :solid, linewidth = 2.6),
        "confound" => (color = :seagreen,   linestyle = :solid, linewidth = 2.6),
        "both"     => (color = :deeppink,   linestyle = :dash,  linewidth = 2.8),
    )

    timing_style = (color = (:gray30, 0.55), linewidth = 6)
    panels = (
        (title = "Clean", grid = (1, 1), curves = ("clean",)),
        (title = "Overlap", grid = (1, 2), curves = ("overlap",)),
        (title = "Confound", grid = (2, 1), curves = ("confound",)),
        (
            title = "Overlap, Confound, and Both",
            grid = (2, 2),
            curves = ("overlap", "confound", "both"),
        ),
    )

    fig = Figure(size = (1080, 800), backgroundcolor = :white)
    axes = Axis[]

    for (panel, case_name) in zip(panels, cases)
        row, col = panel.grid
        show_x = row == 2
        show_y = col == 1

        ax = Axis(
            fig[row, col];
            title = panel.title,
            titlesize = 16,
            titlefont = :bold,
            titlegap = 8,
            xlabel = "Time [s]",
            ylabel = "B2B S",
            xlabelsize = 14,
            ylabelsize = 14,
            xticklabelsize = 12,
            yticklabelsize = 12,
            xticks = x_ticks,
            xticklabelsvisible = show_x,
            xticksvisible = show_x,
            xlabelvisible = show_x,
            yticklabelsvisible = show_y,
            yticksvisible = show_y,
            ylabelvisible = show_y,
            xgridvisible = false,
            ygridvisible = false,
            topspinevisible = false,
            rightspinevisible = false,
            backgroundcolor = :white,
        )

        xlims!(ax, x_limits...)
        ylims!(ax, y_limits...)

        hlines!(
            ax, [0.0];
            color = (:gray45, 0.55),
            linestyle = :dash,
            linewidth = 1.0,
        )

        if timing !== nothing && case_name in timing_window_cases
            y_bar = y_limits[2] - 0.04 * (y_limits[2] - y_limits[1])
            lines!(ax, [timing.start, timing.stop], [y_bar, y_bar]; timing_style...)
        end

        for curve_case in panel.curves
            curve = curves[curve_case]
            lines!(ax, curve.time, curve.values; styles[curve_case]...)
        end

        push!(axes, ax)
    end

    linkxaxes!(axes...)
    linkyaxes!(axes...)

    Label(
        fig[0, 1:2], figure_title;
        fontsize = 25,
        font = :bold,
        padding = (0, 0, 8, 8),
    )

    legend_elements = LineElement[LineElement(; styles[case_name]...) for case_name in cases]
    legend_labels = [uppercasefirst(case_name) for case_name in cases]

    if timing !== nothing && any(case_name -> case_name in timing_window_cases, cases)
        push!(legend_elements, LineElement(; timing_style...))
        push!(legend_labels, timing.label)
    end

    Legend(
        fig[3, 1:2], legend_elements, legend_labels;
        orientation = :horizontal,
        framevisible = false,
        labelsize = 13,
        patchsize = (30, 12),
        tellheight = true,
    )

    colgap!(fig.layout, 28)
    rowgap!(fig.layout, 18)
    rowsize!(fig.layout, 0, Auto(0.10))
    rowsize!(fig.layout, 3, Auto(0.10))

    return fig
end