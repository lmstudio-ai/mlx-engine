"""
Muse Glimmer 1.5 image position patches using derive and override pattern.

Muse Glimmer 1.0 samples its learned position-embedding grid with height and width swapped,
and mlx-vlm always applies that swap. Muse Glimmer 1.5 sets `vision_config.use_ij_pos_encoding`
to sample in row-major order instead, which mlx-vlm ignores, so non-square images get the wrong
position embeddings. Matches the image path of https://github.com/ggml-org/llama.cpp/pull/35153.
"""

from dataclasses import dataclass

import mlx_vlm.models.muse_glimmer as muse_glimmer
import mlx_vlm.models.muse_glimmer.config as muse_glimmer_config
import mlx_vlm.models.muse_glimmer.vision as muse_glimmer_vision


@dataclass
class CompatibleVisionConfig(muse_glimmer_config.VisionConfig):
    use_ij_pos_encoding: bool = False


class CompatiblePatchEmbedder(muse_glimmer_vision.PatchEmbedder):
    def __init__(self, config: CompatibleVisionConfig):
        super().__init__(config)
        # ModelConfig's default vision_config is still the unpatched VisionConfig.
        self.use_ij_pos_encoding = getattr(config, "use_ij_pos_encoding", False)

    def _position_embeddings(self, grid):
        if self.use_ij_pos_encoding:
            # Pre-swap so mlx-vlm's unconditional 1.0 swap restores row-major order.
            grid = [(temporal, width, height) for temporal, height, width in grid]
        return super()._position_embeddings(grid)


def apply_patches():
    """
    Apply Muse Glimmer 1.5 patches by replacing classes in the mlx_vlm module.
    """
    muse_glimmer_config.VisionConfig = CompatibleVisionConfig
    muse_glimmer.VisionConfig = CompatibleVisionConfig
    muse_glimmer_vision.PatchEmbedder = CompatiblePatchEmbedder
