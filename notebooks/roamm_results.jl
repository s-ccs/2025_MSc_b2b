### A Pluto.jl notebook ###
# v1.1.2

using Markdown
using InteractiveUtils

# ╔═╡ 0c23e2c2-ea5d-4d62-a412-e19659191699
begin
    import Pkg
    Pkg.activate(joinpath(@__DIR__, ".."))
end

# ╔═╡ 85d6070f-6cb2-49cc-8ff5-5ca6ec502923
begin
    using Serialization, Statistics, DataFrames, PlutoUI, CairoMakie
    import MScB2B
end

# ╔═╡ 0cc03656-3c89-4611-b1f3-dc76aab1905f
md"""
# ROAMM results

This notebook visualises precomputed results from the ROAMM
natural reading dataset, examining the effects of overlap
correction on decoding performance and back-to-back regression
(B2B) estimates for word length, word frequency and surprisal.

Statistical inference is performed using Wilcoxon signed-rank
tests with threshold-free cluster enhancement (TFCE).

No model fitting is required.
"""

# ╔═╡ c1c790b9-8ae9-4c30-8c4d-c8a705d280e5
TableOfContents()

# ╔═╡ b52683ab-b3a2-4222-8f6f-292e17a3b8d1
scores = deserialize(joinpath(@__DIR__, "..", "results", "ROAMM", "all_roamm_scores.jls"));

# ╔═╡ a143bc81-2bc6-4fcc-b240-ea30822d2ef4
tfce_inputs = MScB2B.prepare_tfce_inputs(scores);

# ╔═╡ 52388cb5-9393-43d6-a5cd-46e92fd1a3a8
combine(groupby(filter(:value => isfinite, dropmissing(scores, :value)), [:pipeline, :measure]),
    :subject => (x -> length(unique(x))) => :participants,
    :target => (x -> length(unique(x))) => :predictors,
    :time => minimum => :first_s, :time => maximum => :last_s)

# ╔═╡ d0dcf1dc-964e-418e-8b83-03be1885f88a
md"""
# Main results
"""

# ╔═╡ 038dc7ab-099b-46e1-909b-4b72d6129c29
md"""
## Decoding correlation (r)

"""

# ╔═╡ 0562a432-4c0a-4ac2-8dd6-09469fc3cb23
MScB2B.plot_roamm_comparison(scores; measure = "decoding_r")

# ╔═╡ 09908031-3b8b-47c0-961a-c0106613af27
MScB2B.plot_score_heatmap(tfce_inputs.chance; measure = "decoding_r")

# ╔═╡ 57cc2b9a-4194-4be4-a3dc-6b41dab821fe
md"""
## Signed B2B coefficient (S)
"""

# ╔═╡ 1cb1d9f7-f284-4a39-b890-9c0edcb7d4b1
MScB2B.plot_roamm_comparison(scores; measure = "b2b_S")

# ╔═╡ 799058c8-0d1c-45b2-ae34-254996aaa82d
MScB2B.plot_score_heatmap(tfce_inputs.chance; measure = "b2b_S")

# ╔═╡ 915187b5-ba14-4664-a5f0-8324b084d784
md"""
## Knockout effect (ΔR)
"""

# ╔═╡ a8e7f650-e5fe-41fb-9e5d-1607c7003d0a
MScB2B.plot_roamm_comparison(scores; measure = "delta_R")

# ╔═╡ 90e16dda-bd55-4524-b7c2-4eddc2ede8c1
md"""
# Supplementary results

Additional analyses are provided to complement the main results.

Absolute B2B coefficients (|S|) illustrate coefficient magnitudes
irrespective of sign, while B2B evaluation scores (R) characterise
predictive performance.

Four-pipeline comparisons provide an overview of the time courses
of decoding and B2B evaluation measures before and after overlap
correction.
"""

# ╔═╡ 16908a5c-fd82-4154-b963-9c0c881da36a
md"""
## Absolute B2B coefficient (|S|)

Absolute coefficients are shown to facilitate comparison with
the signed B2B estimates presented above.
"""

# ╔═╡ 9877ffa4-a976-46b8-9423-08259bda5687
MScB2B.plot_roamm_comparison(scores; measure = "abs_S")

# ╔═╡ 07cef795-bc45-4cda-ac04-951190323b42
md"""
## Four-pipeline comparisons

Comparison of decoding correlations (r) with B2B prediction
performance (R) and predictor knockout effects (ΔR).
"""

# ╔═╡ 182fd136-33f7-49ac-b227-4db87f800e4b
MScB2B.plot_four_pipelines(scores; measure = "b2b_R")

# ╔═╡ c1be1b93-62d6-4f41-88c1-f2b933af0798
MScB2B.plot_four_pipelines(scores; measure = "delta_R")

# ╔═╡ ca2ee99e-8613-4da2-a0fa-60fb03eea439
md"""
# Statistical analysis (TFCE)

Wilcoxon signed-rank tests with TFCE correction across time
were performed using 10,000 permutations.

Curves show **arithmetic means**. Horizontal bars indicate
significant time intervals (p < 0.05, FWE-corrected).

**TFCE analyses are restricted to the 43 participants with data available
across all four pipelines (N = 43).**
"""

# ╔═╡ 6361aba0-17fb-4368-b993-6347c875e642
begin
    nperm = 10_000

    # Against-zero tests
    chance_results = Dict(
        key => MScB2B.wilcoxon_tfce(
            input;
            nperm = nperm,
            two_sided = key[1] == "b2b_S",
        )
        for (key, input) in tfce_inputs.chance
    )

    # Paired pipeline comparisons
    paired_results = Dict(
        key => MScB2B.wilcoxon_tfce(
            input;
            nperm = nperm,
            two_sided = true,
        )
        for (key, input) in tfce_inputs.paired
    )
end;

# ╔═╡ 62c2f8fc-d02f-417c-9d5b-636150b8fad6
roamm_tfce_figure = MScB2B.plot_roamm_tfce(
    tfce_inputs.chance,
    chance_results,
    tfce_inputs.paired,
    paired_results,
)

# ╔═╡ 42935df5-1a84-4c00-8357-028b12143d9c
significance_table = MScB2B.roamm_significance_table(
    chance_results,
    paired_results,
)

# ╔═╡ Cell order:
# ╟─0cc03656-3c89-4611-b1f3-dc76aab1905f
# ╠═0c23e2c2-ea5d-4d62-a412-e19659191699
# ╠═85d6070f-6cb2-49cc-8ff5-5ca6ec502923
# ╠═c1c790b9-8ae9-4c30-8c4d-c8a705d280e5
# ╠═b52683ab-b3a2-4222-8f6f-292e17a3b8d1
# ╠═a143bc81-2bc6-4fcc-b240-ea30822d2ef4
# ╟─52388cb5-9393-43d6-a5cd-46e92fd1a3a8
# ╟─d0dcf1dc-964e-418e-8b83-03be1885f88a
# ╟─038dc7ab-099b-46e1-909b-4b72d6129c29
# ╠═0562a432-4c0a-4ac2-8dd6-09469fc3cb23
# ╠═09908031-3b8b-47c0-961a-c0106613af27
# ╟─57cc2b9a-4194-4be4-a3dc-6b41dab821fe
# ╠═1cb1d9f7-f284-4a39-b890-9c0edcb7d4b1
# ╠═799058c8-0d1c-45b2-ae34-254996aaa82d
# ╟─915187b5-ba14-4664-a5f0-8324b084d784
# ╠═a8e7f650-e5fe-41fb-9e5d-1607c7003d0a
# ╟─90e16dda-bd55-4524-b7c2-4eddc2ede8c1
# ╟─16908a5c-fd82-4154-b963-9c0c881da36a
# ╠═9877ffa4-a976-46b8-9423-08259bda5687
# ╟─07cef795-bc45-4cda-ac04-951190323b42
# ╠═182fd136-33f7-49ac-b227-4db87f800e4b
# ╠═c1be1b93-62d6-4f41-88c1-f2b933af0798
# ╟─ca2ee99e-8613-4da2-a0fa-60fb03eea439
# ╠═6361aba0-17fb-4368-b993-6347c875e642
# ╠═62c2f8fc-d02f-417c-9d5b-636150b8fad6
# ╠═42935df5-1a84-4c00-8357-028b12143d9c
