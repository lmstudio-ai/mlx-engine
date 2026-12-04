import base64
import os
from pathlib import Path
import shutil
import subprocess
import sys
import textwrap

import mlx_engine


QWEN4_ASSET_HASHES = {
    "LICENSE": "bbedc3fda3305820b977265f01b8619d87570a6739de3a5582c3464840f1e57a",
    "encoding_qwen4.py": "65b904c1196040fce39387469b9c94a80d005a031eef441fdcdc282f2ee50ad7",
    "processing_qwen4.py": "8dc71255f89c3011b1b5ff58fc273b924c758a7cc08b80655a319d41b582bef8",
    "tokenization_qwen4.py": "7a1bb22b3161953ec9e706cd112818aeb0243e4cbfc91c3b96ea90d713b8bbc5",
}


def write_fake_qwen4_vocab(path):
    # Real checkpoints ship tiktoken.model; the tokenizer only needs the right size.
    tokens = [bytes([b]) for b in range(256)]
    tokens += [f"tok{i}".encode() for i in range(248_044 - 256)]
    path.write_text(
        "".join(f"{base64.b64encode(t).decode()} {i}\n" for i, t in enumerate(tokens))
    )


def test_qwen4_bundled_asset_hashes():
    import hashlib

    asset_dir = Path(mlx_engine.__file__).parent / "external" / "models" / "qwen4"
    actual = {
        name: hashlib.sha256((asset_dir / name).read_bytes()).hexdigest()
        for name in QWEN4_ASSET_HASHES
    }
    assert actual == QWEN4_ASSET_HASHES
    # Checkpoints ship their own vocabulary; the engine package must not.
    assert not (asset_dir / "tiktoken.model").exists()


def test_qwen4_initialization_is_local_and_read_only(tmp_path):
    metadata_dir = Path(__file__).parent / "data" / "qwen4_remote_code"
    checkpoint = tmp_path / "checkpoint"
    checkpoint.mkdir()
    for source in metadata_dir.iterdir():
        shutil.copyfile(source, checkpoint / source.name)
    write_fake_qwen4_vocab(checkpoint / "tiktoken.model")

    cache_root = tmp_path / "empty-caches"
    home = tmp_path / "empty-home"
    temp_root = tmp_path / "empty-tmp"
    cache_root.mkdir()
    home.mkdir()
    temp_root.mkdir()

    script = textwrap.dedent(
        r"""
        import builtins
        import io
        import json
        import os
        from pathlib import Path
        import socket
        import subprocess
        import sys
        import urllib.request

        checkpoint = Path(sys.argv[1])

        def blocked(operation):
            def fail(*args, **kwargs):
                raise AssertionError(f"blocked {operation}: args={args!r}")
            return fail

        socket.socket.connect = blocked("socket.connect")
        socket.socket.connect_ex = blocked("socket.connect_ex")
        socket.create_connection = blocked("socket.create_connection")
        socket.getaddrinfo = blocked("socket.getaddrinfo")
        urllib.request.urlopen = blocked("urllib.request.urlopen")

        subprocess.Popen = blocked("subprocess.Popen")
        subprocess.run = blocked("subprocess.run")
        subprocess.call = blocked("subprocess.call")
        subprocess.check_call = blocked("subprocess.check_call")
        subprocess.check_output = blocked("subprocess.check_output")

        import mlx_engine
        import mlx_vlm
        from transformers import AutoProcessor, AutoTokenizer

        real_open = builtins.open
        real_io_open = io.open
        real_os_open = os.open
        real_fs_operations = {
            name: getattr(os, name)
            for name in (
                "mkdir",
                "makedirs",
                "remove",
                "rename",
                "replace",
                "rmdir",
                "unlink",
            )
        }

        def guarded_open(opener, file, mode="r", *args, **kwargs):
            if any(flag in mode for flag in "wax+") and os.fspath(file) != os.devnull:
                raise AssertionError(f"blocked filesystem write: {file!r} mode={mode!r}")
            return opener(file, mode, *args, **kwargs)

        builtins.open = lambda file, mode="r", *args, **kwargs: guarded_open(
            real_open, file, mode, *args, **kwargs
        )
        io.open = lambda file, mode="r", *args, **kwargs: guarded_open(
            real_io_open, file, mode, *args, **kwargs
        )
        def guarded_os_open(file, flags, *args, **kwargs):
            write_flags = os.O_WRONLY | os.O_RDWR | os.O_CREAT | os.O_TRUNC | os.O_APPEND
            if flags & write_flags and os.fspath(file) != os.devnull:
                raise AssertionError(
                    f"blocked filesystem write: {file!r} flags={flags!r}"
                )
            return real_os_open(file, flags, *args, **kwargs)

        os.open = guarded_os_open
        os.mkdir = blocked("os.mkdir")
        os.makedirs = blocked("os.makedirs")
        os.remove = blocked("os.remove")
        os.rename = blocked("os.rename")
        os.replace = blocked("os.replace")
        os.rmdir = blocked("os.rmdir")
        os.unlink = blocked("os.unlink")

        tokenizer = AutoTokenizer.from_pretrained(
            checkpoint,
            local_files_only=True,
            trust_remote_code=False,
        )
        assert tokenizer.__class__.__module__ == (
            "mlx_engine.external.models.qwen4.tokenization_qwen4"
        )
        assert tokenizer.encode("hello")

        processor = AutoProcessor.from_pretrained(
            checkpoint,
            local_files_only=True,
            trust_remote_code=False,
        )
        assert processor.__class__.__module__ == (
            "mlx_engine.external.models.qwen4.processing_qwen4"
        )
        assert processor.tokenizer.__class__ is tokenizer.__class__

        packaged_processor = mlx_vlm.utils.load_processor(
            checkpoint,
            add_detokenizer=False,
            local_files_only=True,
            trust_remote_code=False,
        )
        assert packaged_processor.__class__ is processor.__class__

        config = mlx_vlm.utils.load_config(checkpoint)
        architecture, model_type = mlx_vlm.utils.get_model_and_args(
            config,
            checkpoint,
            trust_remote_code=False,
        )
        assert model_type == "qwen4_moe"

        tiny_config = {
            "text_config": {
                "model_type": "qwen4_moe_text",
                "hidden_size": 32,
                "num_hidden_layers": 2,
                "num_attention_heads": 2,
                "linear_num_value_heads": 2,
                "linear_num_key_heads": 1,
                "linear_key_head_dim": 32,
                "linear_value_head_dim": 16,
                "linear_conv_kernel_dim": 4,
                "num_experts": 4,
                "num_experts_per_tok": 2,
                "shared_expert_intermediate_size": 16,
                "moe_intermediate_size": 16,
                "vocab_size": 64,
                "num_key_value_heads": 1,
                "max_position_embeddings": 128,
                "hc_count": 2,
                "hc_lowrank": 8,
                "head_dim": 16,
                "layer_types": ["linear_attention", "indexed_attention"],
                "ple_layer_ids": [],
                "indexer_n_heads": 1,
                "indexer_kv_heads": 1,
                "indexer_head_dim": 16,
                "indexer_budget": 8,
                "indexer_compress_ratio": 4,
                "rope_parameters": {
                    "rope_type": "default",
                    "mrope_section": [1, 1, 0],
                    "rope_theta": 10000,
                    "partial_rotary_factor": 0.25,
                },
                "ngram_vocab_size_base": 31,
                "make_ngram_vocab_size_divisible_by": 8,
                "split_ngram_parts": 2,
                "heads_per_ngram": 2,
                "ple_embed_dim": 16,
                "eos_token_id": 2,
            },
            "vision_config": {
                "depth": 1,
                "hidden_size": 32,
                "intermediate_size": 64,
                "out_hidden_size": 32,
                "num_heads": 4,
                "num_position_embeddings": 16,
                "patch_size": 2,
                "spatial_patch_size": 2,
            },
            "model_type": "qwen4_moe",
            "image_token_id": 60,
            "video_token_id": 61,
            "vision_start_token_id": 59,
            "vocab_size": 64,
        }
        model = architecture.Model(architecture.ModelConfig.from_dict(tiny_config))
        assert model.language_model is not None
        assert model.vision_tower is not None

        builtins.open = real_open
        io.open = real_io_open
        os.open = real_os_open
        for name, operation in real_fs_operations.items():
            setattr(os, name, operation)

        print(json.dumps({"network": "denied", "writes": "denied", "model": model_type}))
        """
    )

    env = {
        **os.environ,
        "HF_HOME": str(cache_root / "hf-home"),
        "HF_HUB_CACHE": str(cache_root / "hub"),
        "HUGGINGFACE_HUB_CACHE": str(cache_root / "legacy-hub"),
        "TRANSFORMERS_CACHE": str(cache_root / "transformers"),
        "XDG_CACHE_HOME": str(cache_root / "xdg"),
        "HOME": str(home),
        "TMPDIR": str(temp_root),
        "HF_HUB_OFFLINE": "1",
        "TRANSFORMERS_OFFLINE": "1",
        "PYTHONDONTWRITEBYTECODE": "1",
    }
    result = subprocess.run(
        [sys.executable, "-I", "-c", script, str(checkpoint)],
        capture_output=True,
        env=env,
        text=True,
    )
    assert result.returncode == 0, result.stderr
    assert '"network": "denied"' in result.stdout
    for cache_name in ("hf-home", "hub", "legacy-hub", "transformers"):
        cache = cache_root / cache_name
        assert not cache.exists() or not any(cache.iterdir())
    assert not any(home.iterdir())
    assert not any(temp_root.iterdir())
