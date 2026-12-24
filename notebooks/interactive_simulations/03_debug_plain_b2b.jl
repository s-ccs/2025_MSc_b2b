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

# ╔═╡ 935bbabc-2a4b-4c74-a80a-5a259f43811f
begin
    import Pkg
    Pkg.activate(joinpath(@__DIR__, "..", ".."))
end

# ╔═╡ 2b3d834f-3db7-4bb7-96f2-a0d3e8c7e12f
begin
    using PlutoUI
    using PlutoLinks: @revise, @ingredients
end

# ╔═╡ a802e38e-c922-48d2-b268-07ffcfd46b3a
@revise using MScB2B

# ╔═╡ c662d8d9-60a6-4f5e-9408-f4f16cec753b
Controls = @ingredients(joinpath(@__DIR__, "simulation_controls.jl"))

# ╔═╡ 73309d5d-76d3-46c9-a01e-e732a1eb14b1
TableOfContents()

# ╔═╡ 3e564340-4d1c-4299-9e58-17bd40856685
md"""
# Plain B2B

Time-resolved back-to-back regression on epoched EEG
without temporal overlap correction. 

All figures display **signed B2B coefficients (S)**.

## Main simulation

Categorical and continuous predictors
"""

# ╔═╡ c88e74f0-112b-4475-bdab-5a4f5ce0f047
@bind sim_cond PlutoUI.confirm(
    Controls.condition_continuous_controls()
)

# ╔═╡ 5a723543-221c-49cc-a736-012bb851958a
begin
    cfg_cond = Controls.condition_config(sim_cond)

    cases_cond = MScB2B.simulate_cond_cont_cases(
        cfg_cond; seed = 12,
    )

    plain_cond = MScB2B.run_plain_b2b(
        cfg_cond,
        cases_cond;
        cross_val_reps = 3,
    )
end;

# ╔═╡ eb35036b-e9aa-414a-a15a-9499259de39e
MScB2B.plot_b2b(
    plain_cond.score_tables,
    cfg_cond;
    target = :condition,
    score_col = :estimate_signed,
)

# ╔═╡ e5d396f9-abb6-4a1b-b3f0-f7a1962263db
MScB2B.plot_b2b(
    plain_cond.score_tables,
    cfg_cond;
    target = :continuous,
    score_col = :estimate_signed,
)

# ╔═╡ d0268352-8bd5-46bb-bf3e-8480fb721dfe
md"""
## Additional simulation

Three correlated continuous predictors
"""

# ╔═╡ ab4024f5-a1ac-4015-b605-40fd13f13458
@bind sim_corr PlutoUI.confirm(
    Controls.correlated_continuous_controls()
)

# ╔═╡ dbe9baf6-e115-4384-9f1b-53ffeb3d4037
begin
    cfg_corr = Controls.correlated_config(sim_corr)

    cases_corr = MScB2B.simulate_corr_cont_cases(
        cfg_corr; seed = 12,
    )

    plain_corr = MScB2B.run_plain_b2b(
        cfg_corr,
        cases_corr;
        cross_val_reps = 3,
    )
end;

# ╔═╡ 1b720358-60c7-4861-891b-08611b5431b7
MScB2B.plot_correlated_b2b(
    plain_corr.score_tables,
    cfg_corr;
    y = :estimate_signed,
    panel = :coefname,
    ylabel = "B2B S",
    title = "Plain B2B",
)

# ╔═╡ Cell order:
# ╠═935bbabc-2a4b-4c74-a80a-5a259f43811f
# ╠═2b3d834f-3db7-4bb7-96f2-a0d3e8c7e12f
# ╠═a802e38e-c922-48d2-b268-07ffcfd46b3a
# ╠═c662d8d9-60a6-4f5e-9408-f4f16cec753b
# ╠═73309d5d-76d3-46c9-a01e-e732a1eb14b1
# ╟─3e564340-4d1c-4299-9e58-17bd40856685
# ╠═c88e74f0-112b-4475-bdab-5a4f5ce0f047
# ╠═5a723543-221c-49cc-a736-012bb851958a
# ╠═eb35036b-e9aa-414a-a15a-9499259de39e
# ╠═e5d396f9-abb6-4a1b-b3f0-f7a1962263db
# ╟─d0268352-8bd5-46bb-bf3e-8480fb721dfe
# ╠═ab4024f5-a1ac-4015-b605-40fd13f13458
# ╠═dbe9baf6-e115-4384-9f1b-53ffeb3d4037
# ╠═1b720358-60c7-4861-891b-08611b5431b7
