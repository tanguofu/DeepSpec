"""GLM-5.2 DSpark draft model.

The DSpark draft model is a standard transformer (not DSA/MLA).
It reuses Qwen3 transformer components (RMSNorm, MLP, RotaryEmbedding)
which are generic enough for GLM-5.2's hidden_size/head_dim configuration.
The key GLM-5.2 adaptations are in the config builder (rope_theta extraction,
sliding_window handling).
"""

from deepspec.modeling.dspark.qwen3.modeling import (
    Qwen3DSparkAttention as Glm5DSparkAttention,
    Qwen3DSparkDecoderLayer as Glm5DSparkDecoderLayer,
    Qwen3DSparkModel,
)


class Glm5DSparkModel(Qwen3DSparkModel):
    """GLM-5.2 DSpark draft model.

    Identical architecture to Qwen3DSparkModel — a standard transformer
    with Markov head. GLM-5.2's DSA attention is NOT used in the draft;
    only the target model's hidden_size (6144) and vocab_size (154880)
    matter for the draft model's dimensions.
    """

    pass


__all__ = [
    "Glm5DSparkModel",
    "Glm5DSparkAttention",
    "Glm5DSparkDecoderLayer",
]
