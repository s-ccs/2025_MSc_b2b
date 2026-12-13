function _sd_get_curve(scores::AbstractDataFrame, case_name::AbstractString; sfreq::Real)
    columns = propertynames(scores)
    all(column -> column in columns, (:r, :case)) ||
        error("`scores` must contain :r and :case. Available columns: $columns")

    case_mask = string.(scores.case) .== case_name
    any(case_mask) || error("No rows found for case = \"$case_name\".")

    time = if :time in columns
        Float64.(scores[case_mask, :time])
    elseif :timepoint in columns
        (Float64.(scores[case_mask, :timepoint]) .- 1) ./ sfreq
    else
        error("`scores` must contain either :time or :timepoint.")
    end

    order = sortperm(time)
    values = Float64.(scores[case_mask, :r])
    return time[order], values[order]
end

function _sd_trim_curve(time::AbstractVector, values::AbstractVector, x_window)
    x_min, x_max = x_window
    keep = (x_min .<= time) .& (time .<= x_max)
    return Float64.(time[keep]), Float64.(values[keep])
end

function _sd_true_effect(cfg, target::Symbol; target_peak::Real = 0.45, use_magnitude::Bool = true)
    raw_effect, label = if target == :condition
        (cfg.β_condition .* UnfoldSim.n170(; sfreq = cfg.sfreq),
         "Ground-truth N170 effect waveform (scaled)")
    elseif target == :continuous
        (cfg.β_continuous .* UnfoldSim.p300(; sfreq = cfg.sfreq),
         "Ground-truth P300 effect waveform (scaled)")
    else
        error("Unknown target: $target. Use :condition or :continuous.")
    end

    effect = Float64.(raw_effect)
    use_magnitude && (effect = abs.(effect))
    peak = maximum(abs, effect)
    scaled_effect = iszero(peak) ? zeros(length(effect)) : Float64(target_peak) .* effect ./ peak
    time = (0:(length(effect) - 1)) ./ cfg.sfreq
    return Float64.(time), scaled_effect, label
end

function _sd_make_axis(position; title, ylabel, show_x, show_y, x_limits, y_limits, x_ticks)
    ax = Axis(
        position;
        title, titlesize = 16, titlefont = :bold, titlegap = 8,
        xlabel = show_x ? "Time [s]" : "",
        ylabel = show_y ? ylabel : "",
        xlabelsize = 14, ylabelsize = 14,
        xticklabelsize = 12, yticklabelsize = 12, xticks = x_ticks,
        xgridvisible = false, ygridvisible = false,
        topspinevisible = false, rightspinevisible = false,
        xticklabelsvisible = show_x, xticksvisible = show_x, xlabelvisible = show_x,
        yticklabelsvisible = show_y, yticksvisible = show_y, ylabelvisible = show_y,
        backgroundcolor = :white,
    )
    xlims!(ax, x_limits...)
    ylims!(ax, y_limits...)
    hlines!(ax, [0.0]; color = (:gray45, 0.55), linestyle = :dash, linewidth = 1.0)
    return ax
end

function plot_standard_decoding_grid(
    scores::AbstractDataFrame,
    cfg;
    target::Symbol,
    x_window = (-0.1, 0.6),
    true_effect_peak::Real = 0.45,
    use_effect_magnitude::Bool = true,
    show_true_effect::Bool = true,
    true_effect_cases = ("overlap", "confound"),
)
    target in (:condition, :continuous) ||
        error("Unknown target: $target. Use :condition or :continuous.")
    figure_title = "$(uppercasefirst(string(target))) decoding"
    ylabel = "Decoding r"

    cases = ("clean", "overlap", "confound", "both")
    styles = Dict(
        "clean"    => (color = :dodgerblue,  linestyle = :solid, linewidth = 2.6),
        "overlap"  => (color = :darkorange, linestyle = :solid, linewidth = 2.6),
        "confound" => (color = :seagreen,   linestyle = :solid, linewidth = 2.6),
        "both"     => (color = :deeppink,  linestyle = :dash,  linewidth = 2.8),
    )
    true_effect_style = (color = :black, linestyle = :dashdot, linewidth = 2.2)

    x_limits = Tuple(Float64.(x_window))
    x_min, x_max = x_limits
    tick_values = collect(ceil(Int, 10 * x_min):floor(Int, 10 * x_max)) ./ 10
    x_ticks = (tick_values, [iszero(tick) ? "0" : string(tick) for tick in tick_values])

    curves = Dict(case => _sd_trim_curve(
        _sd_get_curve(scores, case; sfreq = cfg.sfreq)..., x_limits,
    ) for case in cases)
    t_true, y_true, true_effect_label = _sd_true_effect(
        cfg, target; target_peak = true_effect_peak, use_magnitude = use_effect_magnitude,
    )
    true_curve = _sd_trim_curve(t_true, y_true, x_limits)

    visible_values = vcat((curves[case][2] for case in cases)...)
    show_true_effect && append!(visible_values, true_curve[2])
    filter!(isfinite, visible_values)
    isempty(visible_values) && error("No finite decoding scores inside x_window = $x_window.")
    y_min, y_max = extrema(visible_values)
    y_padding = y_min == y_max ? 0.1 : 0.06 * (y_max - y_min)
    y_limits = (y_min - y_padding, y_max + y_padding)

    fig = Figure(size = (1080, 800), backgroundcolor = :white)
    panels = (
        (title = "Clean", grid = (1, 1), curves = ("clean",)),
        (title = "Overlap", grid = (1, 2), curves = ("overlap",)),
        (title = "Confound", grid = (2, 1), curves = ("confound",)),
        (title = "Overlap, Confound, and Both", grid = (2, 2),
         curves = ("overlap", "confound", "both")),
    )

    axes = Axis[]
    for (panel, case) in zip(panels, cases)
        row, col = panel.grid
        ax = _sd_make_axis(
            fig[row, col]; title = panel.title, ylabel, show_x = row == 2,
            show_y = col == 1, x_limits, y_limits, x_ticks,
        )
        for curve_case in panel.curves
            lines!(ax, curves[curve_case]...; styles[curve_case]...)
        end
        if show_true_effect && case in true_effect_cases
            lines!(ax, true_curve...; true_effect_style...)
        end
        push!(axes, ax)
    end
    linkxaxes!(axes...)
    linkyaxes!(axes...)

    Label(fig[0, 1:2], figure_title; fontsize = 25, font = :bold, padding = (0, 0, 8, 8))
    legend_elements = LineElement[LineElement(; styles[case]...) for case in cases]
    legend_labels = [uppercasefirst(case) for case in cases]
    if show_true_effect
        push!(legend_elements, LineElement(; true_effect_style...))
        push!(legend_labels, true_effect_label)
    end
    Legend(
        fig[3, 1:2], legend_elements, legend_labels;
        orientation = :horizontal, framevisible = false,
        labelsize = 13, patchsize = (30, 12), tellheight = true,
    )

    colgap!(fig.layout, 28)
    rowgap!(fig.layout, 18)
    rowsize!(fig.layout, 0, Auto(0.10))
    rowsize!(fig.layout, 3, Auto(0.10))
    return fig
end
