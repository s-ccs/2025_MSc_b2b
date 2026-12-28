function load_roamm_result_files(root)
    folders = (
        standard      = "01_standard_decoding",
        rerp          = "02_rerp_decoding",
        plain_fit     = "03_plain_b2b",
        two_step_fit  = "05_two_step_b2b",
        plain_eval    = "03_plain_b2b_evaluation",
        two_step_eval = "05_two_step_b2b_evaluation",
    )

    return map(folders) do folder
        files = Dict{String, String}()

        for path in readdir(joinpath(root, folder); join = true)
            isfile(path) && endswith(path, ".jls") || continue

            m = match(r"^(sub-\d+)(?=[_.-]|$)", basename(path))
            isnothing(m) && continue

            files[String(m.captures[1])] = path
        end

        return files
    end
end


function decoding_rows(result, subject, pipeline)
    scores = select(result.scores, :target, :time, :r => :value)
    scores.target = string.(scores.target)
    scores.time = Float64.(scores.time)

    return insertcols!(scores,
        :subject => string(subject),
        :pipeline => pipeline,
        :measure => "decoding_r",
    )
end


function b2b_coefficient_rows(fit, subject, pipeline, predictors)
    coefficients = DataFrame(Unfold.coeftable(fit))
    signed_scores = select(
        coefficients, :coefname => :target, :time, :estimate => :value
    )
    signed_scores.target = replace.(string.(signed_scores.target), r"_c$" => "")
    signed_scores.time = Float64.(signed_scores.time)

    targets = string.(predictors)
    filter!(row -> row.target in targets, signed_scores)

    insertcols!(signed_scores,
        :subject => subject,
        :pipeline => pipeline,
        :measure => "b2b_S",
    )

    magnitude_scores = copy(signed_scores)
    magnitude_scores.value = abs.(signed_scores.value)
    magnitude_scores.measure .= "abs_S"

    return vcat(signed_scores, magnitude_scores)
end


function b2b_evaluation_rows(saved_result, subject, pipeline, default_predictors)
    evaluation = hasproperty(saved_result, :evaluation) ?
        saved_result.evaluation : saved_result
    predictors = hasproperty(saved_result, :predictors) ?
        saved_result.predictors : default_predictors

    times = Float64.(evaluation.times)
    tables = DataFrame[]
    
    for (measure, values) in (("b2b_R", evaluation.R), ("delta_R", evaluation.delta_R))
        for (index, predictor) in enumerate(predictors)
           push!(tables, DataFrame(
                subject = subject,
                target = replace(string(predictor), r"_c$" => ""),
                time = times,
                value = Float64.(values[:, index + 1]),  # intercept.
                pipeline = pipeline,
                measure = measure,
            ))
        end
    end

    return vcat(tables...)
end



function collect_roamm_scores(
    root;
    predictors = (:word_length, :frequency_zipf, :word_surprisal),
)
    files = roamm_result_files(root)
    tables = DataFrame[]

    # Decoding
    for (pipeline, paths) in (
        ("standard", files.standard),
        ("rerp", files.rerp),
    )
        for (subject, path) in paths
            push!(tables,
                decoding_rows(
                    deserialize(path), subject, pipeline,
                ),
            )
        end
    end

    # B2B coefficients
    for (pipeline, paths, field) in (
        ("plain", files.plain_fit, :b2b_fit_plain),
        ("two_step", files.two_step_fit, :b2b_fit_corrected),
    )
        for (subject, path) in paths
            result = deserialize(path)

            push!(tables,
                b2b_coefficient_rows(
                    getproperty(result, field),
                    subject, pipeline, predictors,
                ),
            )
        end
    end

    # B2B evaluation
    for (pipeline, paths) in (
        ("plain", files.plain_eval),
        ("two_step", files.two_step_eval),
    )
        for (subject, path) in paths
            push!(tables,
                b2b_evaluation_rows(
                    deserialize(path),
                    subject, pipeline, predictors,
                ),
            )
        end
    end

    scores = vcat(tables...)

    sort!(scores, [:pipeline, :measure, :subject, :target, :time])

    return scores
end