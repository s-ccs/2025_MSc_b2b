### A Pluto.jl notebook ###
# v1.1.2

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

# ╔═╡ e79b3eba-ffa4-11f1-a33f-652a62f0993d
begin
    import Pkg
    Pkg.activate(joinpath(@__DIR__, "..", ".."))
end

# ╔═╡ 971b0a6f-6f66-4569-9803-e116eb97e793
begin
    using PlutoUI
    using PlutoLinks: @revise, @ingredients
end

# ╔═╡ c189450f-ffd5-41d5-b8e9-1735dc186c79
@revise using MScB2B

# ╔═╡ e4cdb99b-7483-471b-b4a8-46994c349359
Controls = @ingredients(joinpath(@__DIR__, "simulation_controls.jl"))

# ╔═╡ 6b270cd5-dc04-4376-9aba-4a685d02ed1a
TableOfContents()

# ╔═╡ 08963595-21a0-4cf2-8139-1ae1c9a85b24
md"""
# One-step B2B

Temporal overlap correction and back-to-back regression
are integrated into a single analysis of continuous EEG.

All figures display **signed B2B coefficients (S)**.

**Note:** One-step B2B is computationally intensive.
Consider reducing the number of trials for interactive exploration.

## Main simulation

Categorical and continuous predictors
"""

# ╔═╡ 1590fc5f-348c-4f0a-bc56-7d50baa957b8
@bind sim_cond PlutoUI.confirm(
    Controls.condition_continuous_controls()
)

# ╔═╡ d0da03cf-4554-42ad-bc6f-026c810ee0a2
begin
    cfg_cond = Controls.condition_config(sim_cond)

    cases_cond = MScB2B.simulate_cond_cont_cases(
        cfg_cond; seed = 12,
    )

    one_step_cond = MScB2B.run_one_step_b2b(
        cfg_cond,
        cases_cond;
        cross_val_reps = 3,
    )
end;

# ╔═╡ 27649f43-6f8a-47c5-ae82-b7a01b671b2a
MScB2B.plot_b2b(
    one_step_cond.score_tables,
    cfg_cond;
    target = :condition,
    score_col = :estimate_signed,
)

# ╔═╡ c5d730b2-1f5f-4831-ac8f-24a441fa8604
MScB2B.plot_b2b(
    one_step_cond.score_tables,
    cfg_cond;
    target = :continuous,
    score_col = :estimate_signed,
)

# ╔═╡ 5dc229a0-7c91-40c0-9277-f2736c932b55
md"""
## Additional simulation

Three correlated continuous predictors
"""

# ╔═╡ 595e719b-3df6-42ee-93ec-8aa6aabd895d
@bind sim_corr PlutoUI.confirm(
    Controls.correlated_continuous_controls()
)

# ╔═╡ a5c18e5e-7e04-4876-a9a3-76b18fc2bc75
begin
    cfg_corr = Controls.correlated_config(sim_corr)

    cases_corr = MScB2B.simulate_corr_cont_cases(
        cfg_corr; seed = 12,
    )

    one_step_corr = MScB2B.run_one_step_b2b(
        cfg_corr,
        cases_corr;
        cross_val_reps = 3,
    )
end;

# ╔═╡ 60f6c679-c57b-4ca1-b58b-e17f9f491867
MScB2B.plot_correlated_b2b(
    one_step_corr.score_tables,
    cfg_corr;
    y = :estimate_signed,
    panel = :coefname,
    ylabel = "B2B S",
    title = "One-step B2B",
)

# ╔═╡ Cell order:
# ╠═e79b3eba-ffa4-11f1-a33f-652a62f0993d
# ╠═971b0a6f-6f66-4569-9803-e116eb97e793
# ╠═c189450f-ffd5-41d5-b8e9-1735dc186c79
# ╠═e4cdb99b-7483-471b-b4a8-46994c349359
# ╠═6b270cd5-dc04-4376-9aba-4a685d02ed1a
# ╟─08963595-21a0-4cf2-8139-1ae1c9a85b24
# ╠═1590fc5f-348c-4f0a-bc56-7d50baa957b8
# ╠═d0da03cf-4554-42ad-bc6f-026c810ee0a2
# ╠═27649f43-6f8a-47c5-ae82-b7a01b671b2a
# ╠═c5d730b2-1f5f-4831-ac8f-24a441fa8604
# ╠═5dc229a0-7c91-40c0-9277-f2736c932b55
# ╠═595e719b-3df6-42ee-93ec-8aa6aabd895d
# ╠═a5c18e5e-7e04-4876-a9a3-76b18fc2bc75
# ╠═60f6c679-c57b-4ca1-b58b-e17f9f491867
