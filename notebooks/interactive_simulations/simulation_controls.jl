using PlutoUI
using Markdown
import MScB2B



# Shared simulation controls
function common_controls(Child, cfg)
    md"""
    ### General settings

    **Number of trials**

    $(Child(
        :n_trials,
        Slider(
            100:100:2000;
            default = cfg.n_trials,
            show_value = true,
        ),
    ))

    **Pink noise level**

    $(Child(
        :noiselevel,
        Slider(
            0.0:0.05:1.0;
            default = cfg.noiselevel,
            show_value = true,
        ),
    ))

    **Channel noise SD**

    $(Child(
        :channel_noise_sd,
        Slider(
            0.0:0.05:1.0;
            default = cfg.channel_noise_sd,
            show_value = true,
        ),
    ))

    ### Temporal overlap

    **Reference mean inter-event interval (ms)**

    $(Child(
        :overlap_interval_ms,
        Slider(
            150.0:25.0:800.0;
            default = cfg.overlap_interval_ms,
            show_value = true,
        ),
    ))

    **Shift onset by one event**

    $(Child(
        :shift_onset,
        CheckBox(default = cfg.shift_onset),
    ))
    """
end


# Simulation 1: Categorical and continuous predictors
function condition_continuous_controls(
    cfg = MScB2B.ConditionContinuousConfig()
)
    PlutoUI.combine() do Child

        md"""
        ## Simulation parameters

        $(common_controls(Child, cfg))

        **Onset condition bias**

        $(Child(
            :onset_condition_bias,
            Slider(
                -1.0:0.05:1.0;
                default = cfg.onset_condition_bias,
                show_value = true,
            ),
        ))

        ### Predictor correlation

        **Correlation (ρ)**

        $(Child(
            :rho,
            Slider(
                0.0:0.05:0.95;
                default = cfg.rho,
                show_value = true,
            ),
        ))

        ### Component amplitudes

        **N170 intercept**

        $(Child(
            :β0_n170,
            Slider(
                0.0:0.5:10.0;
                default = cfg.β0_n170,
                show_value = true,
            ),
        ))

        **P300 intercept**

        $(Child(
            :β0_p300,
            Slider(
                0.0:0.5:10.0;
                default = cfg.β0_p300,
                show_value = true,
            ),
        ))

        **Condition effect**

        $(Child(
            :β_condition,
            Slider(
                0.0:0.5:10.0;
                default = cfg.β_condition,
                show_value = true,
            ),
        ))

        **Continuous predictor effect**

        $(Child(
            :β_continuous,
            Slider(
                0.0:0.1:6.0;
                default = cfg.β_continuous,
                show_value = true,
            ),
        ))
        """
    end
end


# Simulation 2: Three correlated continuous predictors
function correlated_continuous_controls(
    cfg = MScB2B.CorrelatedContinuousConfig()
)
    PlutoUI.combine() do Child

        md"""
        ## Simulation parameters

        $(common_controls(Child, cfg))

        **Onset predictor bias**

        $(Child(
            :onset_predictor_bias,
            Slider(
                -1.0:0.05:1.0;
                default = cfg.onset_predictor_bias,
                show_value = true,
            ),
        ))

       

        ### Predictor correlations

        **Correlation between X₁ and X₂ (ρ₁₂)**

        $(Child(
            :rho12,
            Slider(
                -0.95:0.05:0.95;
                default = cfg.rho12,
                show_value = true,
            ),
        ))

        **Correlation between X₁ and X₃ (ρ₁₃)**

        $(Child(
            :rho13,
            Slider(
                -0.95:0.05:0.95;
                default = cfg.rho13,
                show_value = true,
            ),
        ))

        **Correlation between X₂ and X₃ (ρ₂₃)**

        $(Child(
            :rho23,
            Slider(
                -0.95:0.05:0.95;
                default = cfg.rho23,
                show_value = true,
            ),
        ))

        ### Component timing

        **Component width (s)**

        $(Child(
            :component_width,
            Slider(
                0.10:0.01:0.20;
                default = cfg.component_width,
                show_value = true,
            ),
        ))

        **Component 1 peak (s)**

        $(Child(
            :peak1,
            Slider(
                0.12:0.01:0.20;
                default = cfg.peak1,
                show_value = true,
            ),
        ))

        **Component 2 peak (s)**

        $(Child(
            :peak2,
            Slider(
                0.40:0.01:0.50;
                default = cfg.peak2,
                show_value = true,
            ),
        ))

        **Component 3 peak (s)**

        $(Child(
            :peak3,
            Slider(
                0.70:0.01:0.80;
                default = cfg.peak3,
                show_value = true,
            ),
        ))

        ### Component amplitudes

        **Shared intercept (β₀)**

        $(Child(
            :β0,
            Slider(
                0.0:0.5:10.0;
                default = cfg.β0,
                show_value = true,
            ),
        ))

        **Shared predictor effect (β)**

        $(Child(
            :β,
            Slider(
                0.0:0.5:10.0;
                default = cfg.β,
                show_value = true,
            ),
        ))
        """
    end
end



# Configuration constructors
function condition_config(sim)
    return MScB2B.ConditionContinuousConfig(; sim...)
end


function correlated_config(sim)
    return MScB2B.CorrelatedContinuousConfig(; sim...)
end