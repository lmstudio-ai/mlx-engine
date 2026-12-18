import mlx.core as mx
import pytest
from mlx_vlm.models.muse_glimmer import config as muse_glimmer_config
from mlx_vlm.models.muse_glimmer import vision as muse_glimmer_vision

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
    config = muse_glimmer_config.ModelConfig.from_dict(
        {
            "vision_config": {
                "pos_emb_height": 4,
                "pos_emb_width": 4,
                "hidden_size": 1,
                "num_attention_heads": 1,
                "num_hidden_layers": 0,
                **position_config,
            }
        }
    )
    embedder = muse_glimmer_vision.VisionModel(config.vision_config).patch_embedder
    embedder.position_embedding_table.weight = mx.arange(16, dtype=mx.float32)[:, None]

    positions = embedder._position_embeddings([(1, 2, 4)])

    assert positions[:, 0].tolist() == expected
