### A Pluto.jl notebook ###
# v1.1.2

using Markdown
using InteractiveUtils

# ╔═╡ bc575d14-0149-11f2-98fe-b102dae2d22c
begin
    import Pkg
    Pkg.activate(joinpath(@__DIR__, ".."))
end

# ╔═╡ 3f433204-838a-4442-aba4-f61d088a854a
begin
    using Serialization
    using PlutoUI
    using MScB2B
end

# ╔═╡ a19fa6b0-d1b3-4adb-b36e-54678ca9b721
md"""
# Simulation results

This notebook visualises precomputed results from the main
and additional simulations, comparing decoding performance
and signed B2B coefficients across analysis pipelines.

No model fitting is required.
"""

# ╔═╡ c13b15de-a35a-4ed3-a8b4-70d77b7d863e
TableOfContents()

# ╔═╡ 5a17ae70-1d66-48c9-b604-83bb0490805e
main = deserialize(
    joinpath(
        @__DIR__, "..",
        "results", "simulation", "main_sim",
        "main_simulation_scores.jls",
    )
);

# ╔═╡ 7d52f907-a2be-4191-bbb3-9f40746a18e1
additional = deserialize(
    joinpath(
        @__DIR__, "..",
        "results", "simulation", "additional_sim",
        "additional_simulation_scores.jls",
    )
);

# ╔═╡ 29d46d99-c4ac-4c93-b39b-820350c28a9b
md"""
# Main simulation: Categorical and continuous predictors

Comparison of five analysis pipelines across four simulation scenarios.
"""

# ╔═╡ b5d3d425-c596-494a-898e-f60f6f07f4dd
md"""
## Standard decoding
"""

# ╔═╡ 8fdd0875-006a-4be4-941d-a076fd9b27f2
MScB2B.plot_standard_decoding(
    main.standard.condition,
    main.cfg;
    target = :condition,
)

# ╔═╡ 346cf87f-c40b-45f9-9c5d-ec38bce94795
MScB2B.plot_standard_decoding(
    main.standard.continuous,
    main.cfg;
    target = :continuous,
)

# ╔═╡ 2721814e-fd75-43c9-878f-abe6a7547cef
md"""
## rERP decoding
"""

# ╔═╡ 52240296-abce-42e1-a8ce-d9516b468475
MScB2B.plot_standard_decoding(
    main.rerp.condition,
    main.cfg;
    target = :condition,
)

# ╔═╡ 8081705f-0634-481b-94a2-907835519c7a
MScB2B.plot_standard_decoding(
    main.rerp.continuous,
    main.cfg;
    target = :continuous,
)

# ╔═╡ 7dc05613-b82e-4c6b-8eab-0659a34e42d0
md"""
## Plain B2B
"""

# ╔═╡ a3ebbe98-bbc1-4d58-a7aa-d554041773a7
MScB2B.plot_b2b(
    main.plain_b2b,
    main.cfg;
    target = :condition,
    score_col = :estimate_signed,
)

# ╔═╡ 0c537f2a-b2a9-457e-8275-642fe65d96f5
MScB2B.plot_b2b(
    main.plain_b2b,
    main.cfg;
    target = :continuous,
    score_col = :estimate_signed,
)

# ╔═╡ 12a340ef-4786-4080-aee2-b08a16f24396
md"""
## One-step B2B
"""

# ╔═╡ fe3b2838-a6ad-44d9-bfc6-1a0958f0698a
MScB2B.plot_b2b(
    main.one_step_b2b,
    main.cfg;
    target = :condition,
    score_col = :estimate_signed,
)

# ╔═╡ bdd37b5a-0fe7-4a45-bbba-c3aa213fb45f
MScB2B.plot_b2b(
    main.one_step_b2b,
    main.cfg;
    target = :continuous,
    score_col = :estimate_signed,
)

# ╔═╡ 1e70c49f-145b-43dc-9ba5-e6355c56b2ce
md"""
## Two-step B2B
"""

# ╔═╡ 0013257c-75d4-4baf-873d-95dc93c9f813
MScB2B.plot_b2b(
    main.two_step_b2b,
    main.cfg;
    target = :condition,
    score_col = :estimate_signed,
)

# ╔═╡ 47296f86-e02c-4477-b446-a4e8b7631843
MScB2B.plot_b2b(
    main.two_step_b2b,
    main.cfg;
    target = :continuous,
    score_col = :estimate_signed,
)

# ╔═╡ 85b29e23-4268-4461-9734-5e6e4e97ee8a


# ╔═╡ 4c5a501b-28f7-471c-b5a1-73eb182e4027


# ╔═╡ 3c1be01f-3c24-4949-b932-061ec8162f58


# ╔═╡ 17e75cb8-3272-4b10-b32e-812cf59e3b77
md"""
# Additional Simulation: Three correlated continuous predictors

Comparison of four analysis pipelines across two simulation scenarios.
"""

# ╔═╡ 87a45be3-1ea0-4bfc-951a-53574a48e810
md"""
## Standard decoding
"""

# ╔═╡ b0699c7c-4fbc-443f-bd2b-86994a728fdb
MScB2B.plot_correlated_decoding(
    additional.standard,
    additional.cfg;
    title = "Standard decoding",
    show_truth = true,
)

# ╔═╡ a77ab1da-04f0-4dc7-8dad-2bc6272c32b4
md"""
## rERP decoding
"""

# ╔═╡ 59d06174-3a7b-4abd-9c4a-493db1454c45
MScB2B.plot_correlated_decoding(
    additional.rerp,
    additional.cfg;
    title = "rERP decoding",
    show_truth = true,
)

# ╔═╡ 63a53168-90ba-4782-9b9d-4f41055c7173
md"""
## Plain B2B
"""

# ╔═╡ 70567cd3-8f37-4342-9f7e-01a9191556b8
MScB2B.plot_correlated_b2b(
    additional.plain_b2b,
    additional.cfg;
    y = :estimate_signed,
    panel = :coefname,
    ylabel = "Signed B2B S",
    title = "Plain B2B",
)

# ╔═╡ ac8bc128-8687-41f7-baa2-e7e79804da29
md"""
## Two-step B2B
"""


# ╔═╡ 1c33b8e5-e178-4d40-819e-3ea6475661b0
MScB2B.plot_correlated_b2b(
    additional.two_step_b2b,
    additional.cfg;
    y = :estimate_signed,
    panel = :coefname,
    ylabel = "Signed B2B S",
    title = "Two-step B2B",
)

# ╔═╡ Cell order:
# ╟─a19fa6b0-d1b3-4adb-b36e-54678ca9b721
# ╠═bc575d14-0149-11f2-98fe-b102dae2d22c
# ╠═3f433204-838a-4442-aba4-f61d088a854a
# ╠═c13b15de-a35a-4ed3-a8b4-70d77b7d863e
# ╠═5a17ae70-1d66-48c9-b604-83bb0490805e
# ╠═7d52f907-a2be-4191-bbb3-9f40746a18e1
# ╟─29d46d99-c4ac-4c93-b39b-820350c28a9b
# ╟─b5d3d425-c596-494a-898e-f60f6f07f4dd
# ╠═8fdd0875-006a-4be4-941d-a076fd9b27f2
# ╠═346cf87f-c40b-45f9-9c5d-ec38bce94795
# ╟─2721814e-fd75-43c9-878f-abe6a7547cef
# ╠═52240296-abce-42e1-a8ce-d9516b468475
# ╠═8081705f-0634-481b-94a2-907835519c7a
# ╟─7dc05613-b82e-4c6b-8eab-0659a34e42d0
# ╠═a3ebbe98-bbc1-4d58-a7aa-d554041773a7
# ╠═0c537f2a-b2a9-457e-8275-642fe65d96f5
# ╟─12a340ef-4786-4080-aee2-b08a16f24396
# ╠═fe3b2838-a6ad-44d9-bfc6-1a0958f0698a
# ╠═bdd37b5a-0fe7-4a45-bbba-c3aa213fb45f
# ╟─1e70c49f-145b-43dc-9ba5-e6355c56b2ce
# ╠═0013257c-75d4-4baf-873d-95dc93c9f813
# ╠═47296f86-e02c-4477-b446-a4e8b7631843
# ╠═85b29e23-4268-4461-9734-5e6e4e97ee8a
# ╠═4c5a501b-28f7-471c-b5a1-73eb182e4027
# ╠═3c1be01f-3c24-4949-b932-061ec8162f58
# ╟─17e75cb8-3272-4b10-b32e-812cf59e3b77
# ╟─87a45be3-1ea0-4bfc-951a-53574a48e810
# ╠═b0699c7c-4fbc-443f-bd2b-86994a728fdb
# ╟─a77ab1da-04f0-4dc7-8dad-2bc6272c32b4
# ╠═59d06174-3a7b-4abd-9c4a-493db1454c45
# ╟─63a53168-90ba-4782-9b9d-4f41055c7173
# ╟─70567cd3-8f37-4342-9f7e-01a9191556b8
# ╟─ac8bc128-8687-41f7-baa2-e7e79804da29
# ╠═1c33b8e5-e178-4d40-819e-3ea6475661b0
