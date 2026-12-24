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

# ╔═╡ ebf4dc54-fcd1-4c8c-bd6d-d12a1dd8dfdc
begin
    import Pkg
    Pkg.activate(joinpath(@__DIR__, "..", ".."))
end

# ╔═╡ 3f8cba13-1394-4ffa-8ce4-3e59e7b5a188
begin
    using PlutoUI
    using PlutoLinks: @revise, @ingredients
    using UnfoldDecode
    using MLJLinearModels: RidgeRegressor
    import MLJ
end

# ╔═╡ a151f6e7-1d0b-4279-b49a-de29dbdd117a
@revise using MScB2B

# ╔═╡ afb7b18a-ea7d-4ca7-ae76-5736fc8052fd
Controls = @ingredients(joinpath(@__DIR__, "simulation_controls.jl"))

# ╔═╡ da119938-3ddd-400f-910e-a516f3580abd
TableOfContents()

# ╔═╡ dcdf1887-fa54-4578-a32a-24d21b63ca36
ridge_model = UnfoldDecode.tunemodel(
    RidgeRegressor(fit_intercept = true);
    nfolds = 5,
    resolution = 10,
    measure = MLJ.rms,
);

# ╔═╡ 9200ae33-a86b-43f4-b415-615471c9a6f0
md"""
# Overlap-corrected decoding

Time-resolved ridge regression following temporal overlap
correction using regression-based ERP estimation and
linear deconvolution.

## Main simulation

Categorical and continuous predictors
"""

# ╔═╡ d3ac4ddd-a188-4601-945a-1342fd6bc44c
@bind sim_cond PlutoUI.confirm(
	Controls.condition_continuous_controls()
)

# ╔═╡ 9cdd0de7-1857-4ba0-a7de-ae26ec6315af
begin
    cfg_cond = Controls.condition_config(sim_cond)

    cases_cond = MScB2B.simulate_cond_cont_cases(
        cfg_cond; seed = 12,
    )

    rerp_condition = MScB2B.run_rerp_decoding(
        cfg_cond,
        cases_cond;
        model = ridge_model,
        target = :condition_num,
        nfolds = 2,
    )

    rerp_continuous = MScB2B.run_rerp_decoding(
        cfg_cond,
        cases_cond;
        model = ridge_model,
        target = :continuous,
        nfolds = 2,
    )
end;

# ╔═╡ 76445274-d007-4385-b168-83a4ca27ab49
MScB2B.plot_standard_decoding(
    rerp_condition.scores,
    cfg_cond;
    target = :condition,
)

# ╔═╡ 424af743-6067-4c5d-a758-74424ceab356
MScB2B.plot_standard_decoding(
    rerp_continuous.scores,
    cfg_cond;
    target = :continuous,
)

# ╔═╡ 39979c16-c895-4e76-becd-0bc4d152d6d4
md"""
## Additional simulation

Three correlated continuous predictors

"""

# ╔═╡ 291aded0-a013-4deb-8d34-59731229f44f
@bind sim_corr PlutoUI.confirm(
    Controls.correlated_continuous_controls()
)

# ╔═╡ 75d7246d-be86-4d2c-8e3c-1a3d09a1ed84
begin
    cfg_corr = Controls.correlated_config(sim_corr)

    cases_corr = MScB2B.simulate_corr_cont_cases(
        cfg_corr; seed = 12,
    )

    rerp_corr = MScB2B.run_rerp_decoding(
        cfg_corr,
        cases_corr;
        model = ridge_model,
        targets = (
            :continuous1,
            :continuous2,
            :continuous3,
        ),
        nfolds = 2,
    )
end;

# ╔═╡ 23839f17-8e35-48b1-ba33-3965103e78e5
MScB2B.plot_correlated_decoding(
    rerp_corr.scores,
    cfg_corr;
    title = "Overlap-corrected decoding",
    show_truth = true,
)

# ╔═╡ Cell order:
# ╠═ebf4dc54-fcd1-4c8c-bd6d-d12a1dd8dfdc
# ╠═3f8cba13-1394-4ffa-8ce4-3e59e7b5a188
# ╠═a151f6e7-1d0b-4279-b49a-de29dbdd117a
# ╠═afb7b18a-ea7d-4ca7-ae76-5736fc8052fd
# ╠═da119938-3ddd-400f-910e-a516f3580abd
# ╠═dcdf1887-fa54-4578-a32a-24d21b63ca36
# ╟─9200ae33-a86b-43f4-b415-615471c9a6f0
# ╠═d3ac4ddd-a188-4601-945a-1342fd6bc44c
# ╠═9cdd0de7-1857-4ba0-a7de-ae26ec6315af
# ╠═76445274-d007-4385-b168-83a4ca27ab49
# ╠═424af743-6067-4c5d-a758-74424ceab356
# ╟─39979c16-c895-4e76-becd-0bc4d152d6d4
# ╠═291aded0-a013-4deb-8d34-59731229f44f
# ╠═75d7246d-be86-4d2c-8e3c-1a3d09a1ed84
# ╠═23839f17-8e35-48b1-ba33-3965103e78e5
