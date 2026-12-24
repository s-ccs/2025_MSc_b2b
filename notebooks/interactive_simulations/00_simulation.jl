### A Pluto.jl notebook ###
# v0.20.21

using Markdown
using InteractiveUtils

# This Pluto notebook uses @bind for interactivity. When running this notebook outside of Pluto, the following 'mock version' of @bind gives bound variables a default value (instead of an error).
macro bind(def, element)
    #! format: off
    return quote
        local iv = try Base.loaded_modules[Base.PkgId(Base.UUID("6e696c72-6542-2067-7265-42206c756150"), "AbstractPlutoDingetjes")].Bonds.initial_value catch; b -> missing; end
        local el = $(esc(element))
        global $(esc(def)) = Core.applicable(Base.get, el) ? Base.get(el) : iv(el)
        el
    end
    #! format: on
end

# ╔═╡ d8e43b36-9d02-4d65-88cd-c05a1089c9d7
begin
    import Pkg
	Pkg.activate(joinpath(@__DIR__, "..", ".."))
end

# ╔═╡ 17e5f213-f37b-42ef-bcc4-1b99ba803dc5
begin
    using PlutoUI
    using PlutoLinks: @revise, @ingredients
    using CairoMakie
    using DataFrames
    using Statistics
    using UnfoldSim
end

# ╔═╡ 856591c0-dbc1-4029-811c-d4906218ed7a

@revise using MScB2B

# ╔═╡ 96b345c8-399e-4d37-8197-ac7504366d4e
Controls = @ingredients(
    joinpath(@__DIR__, "simulation_controls.jl")
)

# ╔═╡ a19571bc-f549-4c4f-a28e-15ed86e7d866
TableOfContents()

# ╔═╡ 9ea3bccc-4094-44a5-b59f-ea99e7b7ddaa
function plot_temporal_overlap(
    no_overlap,
    overlap,
    sfreq;
    duration = 3.0,
    channel = 1,
)
    fig = Figure(size = (950, 480))

    datasets = [no_overlap, overlap]

    titles = [
        "No temporal overlap",
        "Temporal overlap",
    ]

    axs = Axis[]

    for (i, dataset) in enumerate(datasets)

        data = dataset.continuous
        evts = dataset.events_continuous

        n_samples = min(
            size(data, 2),
            round(Int, duration * sfreq),
        )

        times = (0:n_samples-1) ./ sfreq

        latencies = evts.latency[
            evts.latency .<= n_samples
        ]

        onsets = (latencies .- 1) ./ sfreq

        ax = Axis(
            fig[i, 1],
            title = titles[i],
            xlabel = "Time (s)",
            ylabel = "Amplitude",
        )

        lines!(
            ax,
            times,
            data[channel, 1:n_samples];
            color = "#0072B2",
            linewidth = 1.8,
        )

        vlines!(
            ax,
            onsets;
            color = ("#D55E00", 0.7),
            linestyle = :dash,
            linewidth = 1.5,
        )

        xlims!(ax, 0, duration)

        push!(axs, ax)
    end

    linkyaxes!(axs...)

    return fig
end

# ╔═╡ b181dda9-7d3c-4291-acaf-c6319224898b
md"""
# Interactive EEG Simulations

This notebook provides an interactive demonstration of two
simulation designs used to investigate the effects of temporal
overlap and predictor correlation on EEG analysis.

The simulation parameters can be adjusted independently for
each design. The resulting changes are visualised in Part 3.
"""

# ╔═╡ e73a1540-cbb8-472a-8ff2-6b6f1c875db8
md"""
# 1. Main simulation

## Categorical and continuous predictors

A categorical predictor (car or face) modulates the amplitude
of an N170 component, while a continuous predictor modulates
the amplitude of a P300-like component.

Temporal overlap and predictor correlation are manipulated
independently, resulting in four simulation scenarios.

| Scenario | Temporal overlap | Predictor correlation |
|:---------|:----------------:|:---------------------:|
| Clean | No | No |
| Overlap | Yes | No |
| Confound | No | Yes |
| Both | Yes | Yes |
"""

# ╔═╡ 9080b8ed-bf9c-4e67-87c3-3b4a3870ada6
@bind sim_cond Controls.condition_continuous_controls()

# ╔═╡ f4c7ef7f-edc0-415a-b548-fda60c928763
cfg_cond = Controls.condition_config(sim_cond)

# ╔═╡ 53fa9236-990c-4600-9fb3-54b60a528022
cases_cond = MScB2B.simulate_cond_cont_cases(
    cfg_cond;
    seed = 12,
);

# ╔═╡ 8c6c64ad-601d-478c-a3b1-128f39a346b6
first(cases_cond.both.events_continuous, 8)

# ╔═╡ 6f915875-33e3-45f4-ace2-e3ce98825ee0
md"""
### Simulation summary

The following table summarises the empirical predictor
correlation, mean inter-event interval and number of retained
epochs for each scenario.
"""

# ╔═╡ b1e261ac-1d4d-4e06-acb3-52952397fbce
#=╠═╡
let
    scenarios = [:clean, :overlap, :confound, :both]

    rows = map(scenarios) do scenario

        data = getproperty(cases_cond, scenario)

        evts = data.events_continuous

        r = cor(
            evts.condition_num,
            evts.continuous,
        )

        mean_interval = mean(
            diff(evts.latency)
        ) / cfg_cond.sfreq * 1000

        (
            Scenario = String(scenario),
            Correlation = round(r; digits = 3),
            Mean_interval_ms = round(mean_interval; digits = 1),
            Events = nrow(evts),
            Retained_epochs = nrow(data.events_epoched),
        )
    end

    DataFrame(rows)
end
  ╠═╡ =#

# ╔═╡ be409038-741b-4692-89db-96a609f26cce
md"""
### Ground-truth predictor effects

The condition effect is associated with an N170 component.
The continuous predictor effect is associated with a P300-like
component modelled using a Hann window.

The curves below show the component basis functions scaled by
their respective predictor coefficients, excluding the intercepts.
"""

# ╔═╡ b39aad1b-08e0-4121-b9e6-e6ac3b653054
#=╠═╡
let
    n170 = UnfoldSim.n170(
        ; sfreq = cfg_cond.sfreq,
    )

    p300 = UnfoldSim.hanning(
        0.30,
        0.35,
        cfg_cond.sfreq,
    )

    t_n170 = (0:length(n170)-1) ./ cfg_cond.sfreq
    t_p300 = (0:length(p300)-1) ./ cfg_cond.sfreq

    fig = Figure(size = (850, 350))

    ax = Axis(
        fig[1, 1],
        xlabel = "Time (s)",
        ylabel = "Effect amplitude",
        title = "Ground-truth predictor effects",
        xticks = -0.1:0.1:1.0,
    )

    hlines!(
        ax,
        [0.0];
        color = :grey70,
        linestyle = :dash,
    )

    vlines!(
        ax,
        [0.0];
        color = :grey70,
        linestyle = :dash,
    )

    lines!(
        ax,
        t_n170,
        cfg_cond.β_condition .* n170;
        color = "#0072B2",
        linewidth = 3,
        label = "Condition (N170)",
    )

    lines!(
        ax,
        t_p300,
        cfg_cond.β_continuous .* p300;
        color = "#D55E00",
        linewidth = 3,
        label = "Continuous (P300-like)",
    )

    xlims!(ax, -0.1, 1.0)

    axislegend(ax; position = :rt)

    fig
end
  ╠═╡ =#

# ╔═╡ bb9a45ff-7b84-4235-9927-556f1fcab276
md"""
# 2. Additional Simulation 

### Three correlated continuous predictors

Three continuous predictors are sampled from a multivariate
normal distribution with a specified correlation matrix.

Each predictor modulates a separate Hann window component
with a different peak latency.

Two scenarios are generated to investigate the effect of
temporal overlap in the presence of correlated predictors.

| Scenario | Temporal overlap | Predictor correlation |
|:---------|:----------------:|:---------------------:|
| No overlap | No | Specified by ρ |
| Overlap | Yes | Specified by ρ |
"""

# ╔═╡ f5a8fa07-e01d-4b32-ab8c-9c02d092c20e
@bind sim_corr Controls.correlated_continuous_controls()

# ╔═╡ 6607f3d6-f40b-43de-b531-ae74eecf1c50
#=╠═╡
cfg_corr = Controls.correlated_config(sim_corr)
  ╠═╡ =#

# ╔═╡ 805a9dd1-06dd-4182-a36f-f3551b123293
#=╠═╡
cases_corr = MScB2B.simulate_corr_cont_cases(
    cfg_corr;
    seed = 12,
);
  ╠═╡ =#

# ╔═╡ b39c07da-82ee-426d-bbb0-733275627ef0
#=╠═╡
first(cases_corr.overlap.events_continuous, 8)
  ╠═╡ =#

# ╔═╡ 07755b9c-50fb-4bdd-8fde-26cfb286ffad
md"""
### Simulation summary
"""

# ╔═╡ 7a94d31f-12f7-47ea-8455-3b60d3d357f6
#=╠═╡
let
    scenarios = [:no_overlap, :overlap]

    rows = map(scenarios) do scenario

        data = getproperty(cases_corr, scenario)

        evts = data.events_continuous

        mean_interval = mean(
            diff(evts.latency)
        ) / cfg_corr.sfreq * 1000

        (
            Scenario = String(scenario),
            r12 = round(
                cor(evts.continuous1, evts.continuous2);
                digits = 3,
            ),
            r13 = round(
                cor(evts.continuous1, evts.continuous3);
                digits = 3,
            ),
            r23 = round(
                cor(evts.continuous2, evts.continuous3);
                digits = 3,
            ),
            Mean_interval_ms = round(mean_interval; digits = 1),
            Events = nrow(evts),
            Retained_epochs = nrow(data.events_epoched),
        )
    end

    DataFrame(rows)
end
  ╠═╡ =#

# ╔═╡ 8ecc4fe0-1c58-464a-9a92-da07f72df4c9
md"""
### Ground-truth predictor effects

Each predictor modulates a separate component with a shared
amplitude coefficient and component width.

The peak latencies can be adjusted independently using
the sliders.
"""

# ╔═╡ 94800c59-ff18-480b-9767-3a67ec8352df
#=╠═╡
let
    peaks = [
        cfg_corr.peak1,
        cfg_corr.peak2,
        cfg_corr.peak3,
    ]

    colors = [
        "#0072B2",
        "#D55E00",
        "#009E73",
    ]

    fig = Figure(size = (850, 350))

    ax = Axis(
        fig[1, 1],
        xlabel = "Time (s)",
        ylabel = "Effect amplitude",
        title = "Ground-truth predictor effects",
        xticks = -0.1:0.1:1.0,
    )

    hlines!(
        ax,
        [0.0];
        color = :grey70,
        linestyle = :dash,
    )

    vlines!(
        ax,
        [0.0];
        color = :grey70,
        linestyle = :dash,
    )

    for (i, peak) in enumerate(peaks)

        component = UnfoldSim.hanning(
            cfg_corr.component_width,
            peak,
            cfg_corr.sfreq,
        )

        times = (0:length(component)-1) ./ cfg_corr.sfreq

        lines!(
            ax,
            times,
            cfg_corr.β .* component;
            color = colors[i],
            linewidth = 3,
            label = "Predictor $i",
        )
    end

    xlims!(ax, -0.1, 1.0)

    axislegend(ax; position = :rt)

    fig
end
  ╠═╡ =#

# ╔═╡ d1fdd7c0-33f0-4eb3-a333-a3cf4c4c2fdf
md"""
# 3. Visualisation

The following figures illustrate the predictor distributions and temporal overlap in the simulated EEG.
"""

# ╔═╡ 58747e01-f9e0-4847-b6f3-38ec27c31a6b
md"""
### Predictor correlation

The categorical predictor is numerically coded as −1 for cars
and +1 for faces.

The continuous predictor is generated with a specified correlation
with the numerically coded categorical predictor.

Adjust the correlation slider to explore how the distributions
of the continuous predictor change across conditions.
"""

# ╔═╡ f5b67a46-c37e-4956-a28c-2a16c70f46ad
let
    fig = Figure(size = (900, 350))

    scenarios = [
        cases_cond.clean,
        cases_cond.confound,
    ]

    titles = [
        "Uncorrelated predictors",
        "Correlated predictors",
    ]

    colors = ["#0072B2", "#D55E00"]

    for (i, scenario) in enumerate(scenarios)

        evts = scenario.events_continuous

        r = cor(
            evts.condition_num,
            evts.continuous,
        )

        ax = Axis(
            fig[1, i],
            title = "$(titles[i]) (r = $(round(r, digits = 2)))",
            xlabel = "Continuous predictor",
            ylabel = "Count",
        )

        for (j, condition) in enumerate(["car", "face"])

            values = evts.continuous[
                evts.condition .== condition
            ]

            hist!(
                ax,
                values;
                bins = -5.0:0.2:5.0,
                color = (colors[j], 0.55),
                label = condition,
            )
        end

        axislegend(ax)
    end

    save("correlated_cond_cont.svg",fig)
end

# ╔═╡ 47304ca9-8fc3-4e1c-a777-ce537f285a00
md"""
### Predictor correlation matrix

The three continuous predictors are generated with equal
pairwise correlations.

Adjust the correlation slider to explore how the empirical
correlation matrix changes.
"""

# ╔═╡ 123ebb10-2019-4eae-9f35-03f2e2e61fcc
#=╠═╡
let
    evts = cases_corr.no_overlap.events_continuous

    X = Matrix(
        evts[:, [:continuous1, :continuous2, :continuous3]]
    )

    R = cor(X)

    labels = ["X₁", "X₂", "X₃"]

    fig = Figure(size = (500, 400))

    ax = Axis(
        fig[1, 1],
        title = "Empirical predictor correlations",
        xticks = (1:3, labels),
        yticks = (1:3, labels),
        aspect = DataAspect(),
        yreversed = true,
    )

    hm = heatmap!(
        ax,
        R;
        colormap = :RdBu,
        colorrange = (-1, 1),
    )

    for i in 1:3, j in 1:3
        text!(
            ax,
            i,
            j;
            text = string(round(R[i, j]; digits = 2)),
            align = (:center, :center),
            color = abs(R[i, j]) > 0.6 ? :white : :black,
            fontsize = 18,
        )
    end

    Colorbar(
        fig[1, 2],
        hm;
        label = "Pearson's r",
    )

    fig
end
  ╠═╡ =#

# ╔═╡ 96c10990-5a19-4ab8-82b5-ce079a02ec4a
md"""
## Temporal overlap

Without overlap, inter-event intervals exceed the longest component
duration. With overlap, intervals follow a log-normal distribution
that depends on the categorical predictor (main simulation) or
the first continuous predictor (additional simulation).

Vertical dashed lines indicate event onsets.
"""

# ╔═╡ 3a93147e-93eb-4b6e-9b61-567764b6cd6c
#=╠═╡
plot_temporal_overlap(
    cases_cond.clean,
    cases_cond.overlap,
    cfg_cond.sfreq,
)
  ╠═╡ =#

# ╔═╡ 7a728b13-b44c-479b-8655-c2e58fa181b0
#=╠═╡
plot_temporal_overlap(
    cases_corr.no_overlap,
    cases_corr.overlap,
    cfg_corr.sfreq,
)
  ╠═╡ =#

# ╔═╡ Cell order:
# ╠═d8e43b36-9d02-4d65-88cd-c05a1089c9d7
# ╠═17e5f213-f37b-42ef-bcc4-1b99ba803dc5
# ╠═856591c0-dbc1-4029-811c-d4906218ed7a
# ╠═96b345c8-399e-4d37-8197-ac7504366d4e
# ╠═a19571bc-f549-4c4f-a28e-15ed86e7d866
# ╟─9ea3bccc-4094-44a5-b59f-ea99e7b7ddaa
# ╟─b181dda9-7d3c-4291-acaf-c6319224898b
# ╟─e73a1540-cbb8-472a-8ff2-6b6f1c875db8
# ╠═9080b8ed-bf9c-4e67-87c3-3b4a3870ada6
# ╠═f4c7ef7f-edc0-415a-b548-fda60c928763
# ╠═53fa9236-990c-4600-9fb3-54b60a528022
# ╠═8c6c64ad-601d-478c-a3b1-128f39a346b6
# ╟─6f915875-33e3-45f4-ace2-e3ce98825ee0
# ╟─b1e261ac-1d4d-4e06-acb3-52952397fbce
# ╟─be409038-741b-4692-89db-96a609f26cce
# ╟─b39aad1b-08e0-4121-b9e6-e6ac3b653054
# ╟─bb9a45ff-7b84-4235-9927-556f1fcab276
# ╠═f5a8fa07-e01d-4b32-ab8c-9c02d092c20e
# ╠═6607f3d6-f40b-43de-b531-ae74eecf1c50
# ╠═805a9dd1-06dd-4182-a36f-f3551b123293
# ╠═b39c07da-82ee-426d-bbb0-733275627ef0
# ╟─07755b9c-50fb-4bdd-8fde-26cfb286ffad
# ╟─7a94d31f-12f7-47ea-8455-3b60d3d357f6
# ╟─8ecc4fe0-1c58-464a-9a92-da07f72df4c9
# ╟─94800c59-ff18-480b-9767-3a67ec8352df
# ╟─d1fdd7c0-33f0-4eb3-a333-a3cf4c4c2fdf
# ╟─58747e01-f9e0-4847-b6f3-38ec27c31a6b
# ╠═f5b67a46-c37e-4956-a28c-2a16c70f46ad
# ╟─47304ca9-8fc3-4e1c-a777-ce537f285a00
# ╟─123ebb10-2019-4eae-9f35-03f2e2e61fcc
# ╟─96c10990-5a19-4ab8-82b5-ce079a02ec4a
# ╟─3a93147e-93eb-4b6e-9b61-567764b6cd6c
# ╟─7a728b13-b44c-479b-8655-c2e58fa181b0
