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

# ╔═╡ 8f91f8dd-43cc-4647-9e75-14ec2655ec66
begin
    import Pkg
    Pkg.activate(joinpath(@__DIR__, "..", ".."))
end

# ╔═╡ 2fa5548f-161a-49ec-aca3-43af1e90eeb8
begin
    using PlutoUI
    using PlutoLinks: @revise, @ingredients
end

# ╔═╡ c29d038b-fa86-4238-a97e-b8a7b91d689a
@revise using MScB2B

# ╔═╡ 54806a67-8b0a-4a9a-b876-5ae4dad70863
Controls = @ingredients(joinpath(@__DIR__, "simulation_controls.jl"))

# ╔═╡ ef3d2b27-f15b-4dcf-a319-7c03671d068a
TableOfContents()

# ╔═╡ c40b8c1a-7483-484d-819c-05a7449e54f4
md"""
# Two-step B2B

Overlap-corrected single trials are reconstructed using
linear deconvolution, followed by time-resolved
back-to-back regression.

All figures display **signed B2B coefficients (S)**.

## Main simulation

Categorical and continuous predictors
"""

# ╔═╡ c545032d-ffb5-4cf9-a66d-4784b07b7ad8
@bind sim_cond PlutoUI.confirm(
    Controls.condition_continuous_controls()
)

# ╔═╡ bbf36e23-59ef-4814-bb08-841b82955ecc
begin
    cfg_cond = Controls.condition_config(sim_cond)

    cases_cond = MScB2B.simulate_cond_cont_cases(
        cfg_cond; seed = 12,
    )

    two_step_cond = MScB2B.run_two_step_b2b(
        cfg_cond,
        cases_cond;
        cross_val_reps = 3,
    )
end;

# ╔═╡ 04d19d80-63d7-47bb-97dd-40e6ea2b2dbe
MScB2B.plot_b2b(
    two_step_cond.score_tables,
    cfg_cond;
    target = :condition,
    score_col = :estimate_signed,
)

# ╔═╡ 8aa33d44-b9b8-4593-9039-67c47c6268de
MScB2B.plot_b2b(
    two_step_cond.score_tables,
    cfg_cond;
    target = :continuous,
    score_col = :estimate_signed,
)

# ╔═╡ 58deb93e-5336-4d56-a1db-fc518baca9fe
md"""
## Additional simulation

Three correlated continuous predictors
"""

# ╔═╡ 2ee6625b-f614-4eeb-9c2c-ed350f3f453d
@bind sim_corr PlutoUI.confirm(
    Controls.correlated_continuous_controls()
)

# ╔═╡ 408c8507-7741-4507-b8aa-3e4e7ba29928
begin
    cfg_corr = Controls.correlated_config(sim_corr)

    cases_corr = MScB2B.simulate_corr_cont_cases(
        cfg_corr; seed = 12,
    )

    two_step_corr = MScB2B.run_two_step_b2b(
        cfg_corr,
        cases_corr;
        cross_val_reps = 3,
    )
end;

# ╔═╡ 11962a0b-e215-40f1-91db-b9bc9d6a6cab
MScB2B.plot_correlated_b2b(
    two_step_corr.score_tables,
    cfg_corr;
    y = :estimate_signed,
    panel = :coefname,
    ylabel = "B2B S",
    title = "Two-step B2B",
)

# ╔═╡ Cell order:
# ╠═8f91f8dd-43cc-4647-9e75-14ec2655ec66
# ╠═2fa5548f-161a-49ec-aca3-43af1e90eeb8
# ╠═c29d038b-fa86-4238-a97e-b8a7b91d689a
# ╠═54806a67-8b0a-4a9a-b876-5ae4dad70863
# ╠═ef3d2b27-f15b-4dcf-a319-7c03671d068a
# ╟─c40b8c1a-7483-484d-819c-05a7449e54f4
# ╠═c545032d-ffb5-4cf9-a66d-4784b07b7ad8
# ╠═bbf36e23-59ef-4814-bb08-841b82955ecc
# ╠═04d19d80-63d7-47bb-97dd-40e6ea2b2dbe
# ╠═8aa33d44-b9b8-4593-9039-67c47c6268de
# ╟─58deb93e-5336-4d56-a1db-fc518baca9fe
# ╠═2ee6625b-f614-4eeb-9c2c-ed350f3f453d
# ╠═408c8507-7741-4507-b8aa-3e4e7ba29928
# ╠═11962a0b-e215-40f1-91db-b9bc9d6a6cab
