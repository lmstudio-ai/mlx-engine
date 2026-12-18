import mlx.core as mx
import pytest
from mlx_vlm.models import muse_glimmer
from mlx_vlm.utils import update_module_configs

import mlx_engine.model_kit  # noqa: F401


@pytest.mark.parametrize(
    ("position_config", "expected"),
    [
        ({}, [0.5, 2.5, 4.5, 6.5, 8.5, 10.5, 12.5, 14.5]),
        ({"use_ij_pos_encoding": True}, [2, 3, 4, 5, 10, 11, 12, 13]),
    ],
    ids=["legacy", "ij"],
)
def test_position_embeddings_on_rectangular_grid(position_config, expected):
    config_dict = {
        "vision_config": {
            "pos_emb_height": 4,
            "pos_emb_width": 4,
            "hidden_size": 1,
            "num_attention_heads": 1,
            "num_hidden_layers": 0,
            **position_config,
        }
    }
    config = muse_glimmer.ModelConfig.from_dict(config_dict)
    config = update_module_configs(config, muse_glimmer, config_dict, ["vision"])
    embedder = muse_glimmer.VisionModel(config.vision_config).patch_embedder
    embedder.position_embedding_table.weight = mx.arange(16, dtype=mx.float32)[:, None]

    positions = embedder._position_embeddings([(1, 2, 4)])

    assert positions[:, 0].tolist() == expected
