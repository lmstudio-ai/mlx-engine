from transformers import PretrainedConfig


class Qwen4Config(PretrainedConfig):
    model_type = "qwen4"


class Qwen4MoeConfig(PretrainedConfig):
    model_type = "qwen4_moe"
