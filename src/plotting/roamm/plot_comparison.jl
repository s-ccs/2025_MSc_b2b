# ------------------------------------------------------------------
# Shared plotting settings
# ------------------------------------------------------------------

const ROAMM_TARGETS = (
    "word_length"    => "Word length",
    "frequency_zipf" => "Zipf frequency",
    "word_surprisal" => "Word surprisal",
)

const ROAMM_PIPELINES = Dict(
    "standard" => ("Standard decoding", "#0072B2"),
    "rerp"     => ("rERP decoding", "#D55E00"),
    "plain"    => ("Plain B2B", "#009E73"),
    "two_step" => ("Two-step B2B", "#CC79A7"),
)

const ROAMM_LABELS = Dict(
    "decoding_r" => "Decoding correlation (r)",
    "b2b_S"      => "Signed B2B S",
    "abs_S"      => "Absolute B2B S",
    "b2b_R"      => "B2B correlation (R)",
    "delta_R"    => "Knockout effect (ΔR)",
)


# ------------------------------------------------------------------
# Descriptive statistics
# ------------------------------------------------------------------

function winsorized_mean(x; proportion = 0.2)
    v = sort(collect(x))
    k = floor(Int, proportion * length(v))

    k == 0 && return mean(v)

    v[1:k] .= v[k + 1]
    v[end-k+1:end] .= v[end-k]

    return mean(v)
end


function summarize_matched_scores(scores, pipelines)
    selected = [(p, m) for (p, m) in pipelines]

    data = filter(
        r -> (r.pipeline, r.measure) in selected &&
             !ismissing(r.value) && isfinite(r.value),
        scores,
    )

    # One value per participant, predictor and time point
    individual = combine(
        groupby(data, [:subject, :pipeline, :measure, :target, :time]),
        :value => mean => :value,
    )

    # Match observations across pipelines
    matched = filter(
        g -> nrow(g) == length(pipelines),
        groupby(individual, [:subject, :target, :time]);
        ungroup = true,
    )

    # Group-level winsorized mean
    summary = combine(
        groupby(matched, [:pipeline, :measure, :target, :time]),
        :value => winsorized_mean => :winsor20,
    )

    sort!(summary, :time)

    return summary, length(unique(matched.subject))
end


# ------------------------------------------------------------------
# Shared comparison figure
# ------------------------------------------------------------------

function plot_pipeline_curves(
    scores,
    pipelines;
    title,
    ylabel,
    window = (-0.5, 1.0),
    ylim = nothing,
)
    summary, n = summarize_matched_scores(scores, pipelines)

    fig = Figure(size = (1500, 480))
    colgap!(fig.layout, 40)

    axes = Axis[]

    for (i, (target, name)) in enumerate(ROAMM_TARGETS)

        ax = Axis(
            fig[1, i],
            title = name,
            xlabel = "Time relative to fixation onset (s)",
            ylabel = i == 1 ? ylabel : "",
            xticks = -0.5:0.25:1.0,
            yticklabelsvisible = i == 1,
            yticksvisible = i == 1,
            topspinevisible = false,
            rightspinevisible = false,
            xgridvisible = false,
            ygridvisible = false,
        )

        push!(axes, ax)

        for (pipeline, measure) in pipelines

            sm = filter(
                r -> r.pipeline == pipeline &&
                     r.measure == measure &&
                     r.target == target,
                summary,
            )

            label, color = ROAMM_PIPELINES[pipeline]

            # Distinguish measures in four-pipeline comparisons
            if length(pipelines) == 4
                metric = measure == "decoding_r" ? "r" :
                         measure == "b2b_R" ? "R" : "ΔR"

                label = "$label ($metric)"
            end

            lines!(
                ax, sm.time, sm.winsor20;
                color = color,
                linewidth = 2.5,
                label = label,
            )
        end

        # Fixation onset and zero reference
        vlines!(ax, [0.0], color = (:black, 0.5), linestyle = :dash)
        hlines!(ax, [0.0], color = (:gray, 0.4), linestyle = :dash)

        xlims!(ax, window...)
        ylim !== nothing && ylims!(ax, ylim...)
    end

    linkyaxes!(axes...)

    # Shared legend
    Legend(
        fig[2, 1:3],
        axes[1],
        orientation = :horizontal,
        framevisible = false,
    )

    Label(
        fig[0, 1:3],
        "$title (20% winsorized mean, N = $n)",
        fontsize = 22,
        font = :bold,
    )

    return fig
end


# ------------------------------------------------------------------
# Two-pipeline comparisons
# ------------------------------------------------------------------

function plot_roamm_comparison(
    scores;
    measure = "decoding_r",
    window = (-0.5, 1.0),
    ylim = nothing,
)
    decoding = measure == "decoding_r"

    pipelines = decoding ? (
        ("standard", measure),
        ("rerp", measure),
    ) : (
        ("plain", measure),
        ("two_step", measure),
    )

    title = decoding ?
        "ROAMM — Standard vs rERP decoding" :
        "ROAMM — Plain vs Two-step B2B"

    return plot_pipeline_curves(
        scores,
        pipelines;
        title = title,
        ylabel = ROAMM_LABELS[measure],
        window = window,
        ylim = ylim,
    )
end


# ------------------------------------------------------------------
# Four-pipeline comparisons
# ------------------------------------------------------------------

function plot_four_pipelines(
    scores;
    measure = "b2b_R",
    window = (-0.5, 1.0),
    ylim = nothing,
)
    measure in ("b2b_R", "delta_R") ||
        throw(ArgumentError("Choose b2b_R or delta_R."))

    pipelines = (
        ("standard", "decoding_r"),
        ("rerp", "decoding_r"),
        ("plain", measure),
        ("two_step", measure),
    )

    ylabel = measure == "b2b_R" ?
        "Correlation (r / R)" :
        "Decoding r / B2B ΔR"

    return plot_pipeline_curves(
        scores,
        pipelines;
        title = "ROAMM — Four-pipeline comparison",
        ylabel = ylabel,
        window = window,
        ylim = ylim,
    )
end