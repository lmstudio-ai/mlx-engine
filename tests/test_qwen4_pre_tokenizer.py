import base64
import json
import logging
from types import SimpleNamespace

import mlx_lm
import pytest
from transformers import AutoTokenizer

import mlx_engine.model_kit.batched_vision.model_kit as model_kit_module
from mlx_engine.model_kit.batched_vision.model_kit import BatchedVisionModelKit
from mlx_engine.model_kit.model_kit import ModelKit
from mlx_engine.utils.fix_qwen4_pre_tokenizer import (
    QWEN4_PRETOKENIZE_REGEX,
    fix_qwen4_pre_tokenizer,
)

# Hindi "namaste": letters plus vowel signs (combining marks) that Qwen4 keeps together.
MARKED_WORD = "नमस्ते"


def write_tiktoken_checkpoint(path, model_type="qwen4_moe"):
    """A tiny checkpoint that, like the official Qwen4 layout, ships only tiktoken.model."""
    path.mkdir(parents=True, exist_ok=True)
    tokens = [bytes([b]) for b in range(256)] + [b"he", b"ll", b"hello"]
    (path / "tiktoken.model").write_text(
        "".join(f"{base64.b64encode(t).decode()} {i}\n" for i, t in enumerate(tokens))
    )
    (path / "config.json").write_text(json.dumps({"model_type": model_type}))
    special = {
        str(len(tokens) + i): {
            "content": content,
            "special": True,
            "lstrip": False,
            "rstrip": False,
            "normalized": False,
            "single_word": False,
        }
        for i, content in enumerate(["<|endoftext|>", "<|im_end|>"])
    }
    (path / "tokenizer_config.json").write_text(
        json.dumps(
            {
                "tokenizer_class": "Qwen4Tokenizer",
                "eos_token": "<|im_end|>",
                "pad_token": "<|endoftext|>",
                "added_tokens_decoder": special,
            }
        )
    )
    return path


def pieces(tokenizer, text):
    pre_tokenizer = tokenizer.backend_tokenizer.pre_tokenizer
    return [piece for piece, _ in pre_tokenizer.pre_tokenize_str(text)]


def split_regex(tokenizer):
    pre_tokenizer = json.loads(tokenizer.backend_tokenizer.to_str())["pre_tokenizer"]
    return pre_tokenizer["pretokenizers"][0]["pattern"]["Regex"]


@pytest.fixture
def checkpoint(tmp_path):
    return write_tiktoken_checkpoint(tmp_path / "qwen4")


def test_tiktoken_only_checkpoint_gets_qwen4_pre_tokenizer(checkpoint):
    tokenizer = mlx_lm.tokenizer_utils.load(checkpoint)
    # transformers rebuilds tiktoken-only Qwen4 checkpoints with Qwen3.5's pattern.
    assert len(pieces(tokenizer, MARKED_WORD)) > 1

    fix_qwen4_pre_tokenizer(tokenizer=tokenizer, model_type="qwen4_moe")

    assert split_regex(tokenizer) == QWEN4_PRETOKENIZE_REGEX
    assert len(pieces(tokenizer, MARKED_WORD)) == 1
    assert pieces(tokenizer, "123") == ["1", "2", "3"]
    assert tokenizer.encode("hello") == [258]


def test_correct_tokenizer_json_is_left_unchanged(checkpoint, tmp_path, caplog):
    tokenizer = mlx_lm.tokenizer_utils.load(checkpoint)
    fix_qwen4_pre_tokenizer(tokenizer=tokenizer, model_type="qwen4_moe")
    # A checkpoint that ships Qwen's tokenizer.json, like our MLX conversions.
    fixed_checkpoint = tmp_path / "with_tokenizer_json"
    tokenizer._tokenizer.save_pretrained(fixed_checkpoint)
    (fixed_checkpoint / "config.json").write_text(
        json.dumps({"model_type": "qwen4_moe"})
    )

    reloaded = mlx_lm.tokenizer_utils.load(fixed_checkpoint)
    before = reloaded._tokenizer.backend_tokenizer.to_str()
    caplog.clear()
    with caplog.at_level(logging.INFO):
        fix_qwen4_pre_tokenizer(tokenizer=reloaded, model_type="qwen4_moe")

    assert reloaded._tokenizer.backend_tokenizer.to_str() == before
    assert "Replaced" not in caplog.text


def test_other_model_types_are_untouched(tmp_path):
    checkpoint = write_tiktoken_checkpoint(tmp_path / "qwen3_5", model_type="qwen3_5")
    tokenizer = AutoTokenizer.from_pretrained(checkpoint)
    before = tokenizer.backend_tokenizer.to_str()

    fix_qwen4_pre_tokenizer(tokenizer=tokenizer, model_type="qwen3_5")

    assert tokenizer.backend_tokenizer.to_str() == before


def test_vision_kit_fixes_kit_and_processor_tokenizers(checkpoint, monkeypatch):
    # Image prompts are re-tokenized by the processor's tokenizer, a separate instance.
    processor = SimpleNamespace(
        tokenizer=AutoTokenizer.from_pretrained(checkpoint, trust_remote_code=False)
    )
    monkeypatch.setattr(
        model_kit_module.mlx_vlm.utils,
        "load_config",
        lambda *args, **kwargs: {"model_type": "qwen4_moe"},
    )
    monkeypatch.setattr(
        model_kit_module.mlx_vlm.utils,
        "load_image_processor",
        lambda *args, **kwargs: None,
    )
    monkeypatch.setattr(
        model_kit_module.mlx_vlm.utils,
        "load_processor",
        lambda *args, **kwargs: processor,
    )

    kit = BatchedVisionModelKit(
        checkpoint, prefill_step_size=512, enable_disk_cache=False
    )

    assert len(pieces(kit.tokenizer, MARKED_WORD)) == 1
    assert len(pieces(kit.processor.tokenizer, MARKED_WORD)) == 1


def test_vocab_only_model_kit_fixes_tokenizer(checkpoint):
    kit = ModelKit(checkpoint, prefill_step_size=512, vocab_only=True)

    assert len(pieces(kit.tokenizer, MARKED_WORD)) == 1


def test_fixed_tokenizer_supports_structured_output(checkpoint):
    # The vendored slow tokenizer broke structured output: llguidance needs a fast tokenizer.
    from mlx_vlm.structured import build_json_schema_logits_processor

    tokenizer = mlx_lm.tokenizer_utils.load(checkpoint)
    fix_qwen4_pre_tokenizer(tokenizer=tokenizer, model_type="qwen4_moe")

    assert tokenizer._tokenizer.is_fast
    build_json_schema_logits_processor(
        tokenizer._tokenizer,
        {"type": "object", "properties": {"a": {"type": "string"}}},
    )
