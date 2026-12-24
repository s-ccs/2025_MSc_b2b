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

# ╔═╡ 68307fde-996d-11f1-9b14-6d01c4c95307
begin
    import Pkg
    Pkg.activate(joinpath(@__DIR__, "..", ".."))
end

# ╔═╡ e50fcf1e-b7f4-4a76-88cc-8600054621b5
begin
    using PlutoUI
    using PlutoLinks: @revise, @ingredients
    using UnfoldDecode
    using MLJLinearModels: RidgeRegressor
    import MLJ
end

# ╔═╡ 606db5b4-b959-4b78-ba30-dc26a02cfc41
@revise using MScB2B

# ╔═╡ c9a67dce-c511-440a-8e55-94582196c4ff
Controls = @ingredients(joinpath(@__DIR__, "simulation_controls.jl"))

# ╔═╡ f89289c4-0d23-4f5d-a521-0128619af914
TableOfContents()

# ╔═╡ 4a10b5fc-63f3-4525-bd1f-86a3093a5098
ridge_model = UnfoldDecode.tunemodel(
    RidgeRegressor(fit_intercept = true);
    nfolds = 5,
    resolution = 10,
    measure = MLJ.rms,
);

# ╔═╡ a490881b-cab1-4250-ac72-545a03a4cec5
md"""
# Standard decoding: 

Time-resolved ridge regression on epoched EEG without temporal overlap correction.
"""

# ╔═╡ c1dbc92d-9f76-46b9-bc66-3b20d9f4a06c
md"""
## Main Simulation

Condition + Continuous Simulation
"""

# ╔═╡ b4814f31-7900-4674-8a71-a93ad282ced1
@bind sim_cond PlutoUI.confirm(
    Controls.condition_continuous_controls()
)

# ╔═╡ f5fcd9ef-4fd1-49c5-864e-7b39651b3034
begin
    cfg_cond = Controls.condition_config(sim_cond)

    cases_cond = MScB2B.simulate_cond_cont_cases(
        cfg_cond; seed = 12,
    )

    standard_condition = MScB2B.run_standard_decoding(
        cfg_cond,
        cases_cond;
        model = ridge_model,
        target = :condition_num,
        nfolds = 2,
        seed = 12,
    )

    standard_continuous = MScB2B.run_standard_decoding(
        cfg_cond,
        cases_cond;
        model = ridge_model,
        target = :continuous,
        nfolds = 2,
        seed = 12,
    )
end;

# ╔═╡ 23ede3fe-6ac5-4cbe-8488-5917e357d9a6
MScB2B.plot_standard_decoding(
    standard_condition.scores,
    cfg_cond;
    target = :condition,
)

# ╔═╡ 4ca3c31f-7dcd-4e1a-9ec0-7a521b4b09d9
MScB2B.plot_standard_decoding(
    standard_continuous.scores,
    cfg_cond;
    target = :continuous,
)

# ╔═╡ a1171a55-019d-45c1-9ae8-b70b45faaf27
md"""
## Additional Simulation

Correlated Continuous Simulation
"""

# ╔═╡ f6d48031-7e47-42e1-b0bd-e92e7d45cf31
@bind sim_corr PlutoUI.confirm(
    Controls.correlated_continuous_controls()
)

# ╔═╡ ae7ee917-6ee7-43d1-8a5c-568fd05ee420
begin
    cfg_corr = Controls.correlated_config(sim_corr)

    cases_corr = MScB2B.simulate_corr_cont_cases(
        cfg_corr; seed = 12,
    )

    standard_corr = MScB2B.run_standard_decoding(
        cfg_corr,
        cases_corr;
        model = ridge_model,
        targets = (
            :continuous1,
            :continuous2,
            :continuous3,
        ),
        nfolds = 2,
        seed = 12,
    )
end;

# ╔═╡ 340a6cf7-f2bf-4db3-8aa0-081e184b1e46
MScB2B.plot_correlated_decoding(
    standard_corr.scores,
    cfg_corr;
    title = "Standard decoding",
    show_truth = true,
)

# ╔═╡ Cell order:
# ╠═68307fde-996d-11f1-9b14-6d01c4c95307
# ╠═e50fcf1e-b7f4-4a76-88cc-8600054621b5
# ╠═606db5b4-b959-4b78-ba30-dc26a02cfc41
# ╠═c9a67dce-c511-440a-8e55-94582196c4ff
# ╠═f89289c4-0d23-4f5d-a521-0128619af914
# ╠═4a10b5fc-63f3-4525-bd1f-86a3093a5098
# ╟─a490881b-cab1-4250-ac72-545a03a4cec5
# ╟─c1dbc92d-9f76-46b9-bc66-3b20d9f4a06c
# ╠═b4814f31-7900-4674-8a71-a93ad282ced1
# ╠═f5fcd9ef-4fd1-49c5-864e-7b39651b3034
# ╠═23ede3fe-6ac5-4cbe-8488-5917e357d9a6
# ╠═4ca3c31f-7dcd-4e1a-9ec0-7a521b4b09d9
# ╟─a1171a55-019d-45c1-9ae8-b70b45faaf27
# ╠═f6d48031-7e47-42e1-b0bd-e92e7d45cf31
# ╠═ae7ee917-6ee7-43d1-8a5c-568fd05ee420
# ╠═340a6cf7-f2bf-4db3-8aa0-081e184b1e46
