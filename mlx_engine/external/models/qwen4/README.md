# Qwen4 tokenizer and processor compatibility

This directory contains the Qwen4 tokenizer and processor implementation needed to load Qwen4 checkpoints without executing code from model directories.

## Provenance

The upstream files are from `Qwen/Qwen4-35B-A3B` revision `849378c8db0d4537b7c6731738147378729d8920`. That revision is byte-identical to revision `c06f0c19d9411aba77f8d5948f69ae825c7161cb`, where support was first reviewed. `tokenization_qwen4.py` is adapted to parse the local vocabulary directly instead of using tiktoken's cache-enabled file loader; its upstream SHA-256 is `ce4252e2cbc736892abbb28b20270c3aa72246c42699367d926de1128e6eaa18`.

| File | SHA-256 |
| --- | --- |
| `tokenization_qwen4.py` | `7a1bb22b3161953ec9e706cd112818aeb0243e4cbfc91c3b96ea90d713b8bbc5` |
| `processing_qwen4.py` | `8dc71255f89c3011b1b5ff58fc273b924c758a7cc08b80655a319d41b582bef8` |
| `encoding_qwen4.py` | `65b904c1196040fce39387469b9c94a80d005a031eef441fdcdc282f2ee50ad7` |
| `LICENSE` | `bbedc3fda3305820b977265f01b8619d87570a6739de3a5582c3464840f1e57a` |

The vocabulary file `tiktoken.model` is not included: every Qwen4 checkpoint ships its own, and the tokenizer reads it from the checkpoint. A copy (SHA-256 `0962a705e31bbe4a227efd28017240ad97378a5aeb16ea0fa0b818048dda7315`) is kept as test data in `tests/data/qwen4_remote_code`.

The upstream `qwen4_detector.py` is not included. It is an SGLang tool-call parser and is not imported by the tokenizer or processor.

## License and runtime dependencies

The upstream files are licensed under Apache-2.0; the upstream license is included as `LICENSE`. The implementation uses Python's standard library plus the installed `transformers`, `tokenizers`, and `tiktoken` packages. `xgrammar` is an optional lazy import used only by `Qwen4Tokenizer.init_xgrammar`.

The tokenizer reads the checkpoint's `tiktoken.model` during initialization. Its `save_vocabulary` method can copy that file to a caller-selected output directory. The tokenizer and processor do not perform network requests, launch processes, dynamically import checkpoint code, or write files during initialization or inference.
