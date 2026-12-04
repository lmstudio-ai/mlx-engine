import logging
import traceback

from tokenizers import Regex, pre_tokenizers

logger = logging.getLogger(__name__)

_QWEN4_MODEL_TYPES = ["qwen4", "qwen4_exp", "qwen4_moe", "qwen4_text", "qwen4_moe_text"]

# Qwen4's split pattern, from the official checkpoint's tokenizer-compat/tokenizer.json.
# Unlike Qwen3.5 it keeps combining marks (\p{M}) with their letters and splits single digits.
QWEN4_PRETOKENIZE_REGEX = (
    r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+|\p{N}"
    r"| ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+"
)

# Devanagari "namaste": letters and vowel signs (combining marks) that form one word.
_MARKED_WORD = "नमस्ते"


def fix_qwen4_pre_tokenizer(*, tokenizer, model_type: str | None) -> None:
    """
    transformers maps Qwen4 checkpoints to Qwen3_5Tokenizer, which rebuilds the tokenizer with
    Qwen3.5's pre-tokenizer when a checkpoint ships only tiktoken.model. That pattern splits words
    at combining marks, so Hindi, Thai, Tamil, Bengali, and vocalized Arabic tokenize differently
    from training. Checkpoints that ship Qwen's tokenizer.json already have the right pattern.

    If the tokenizer splits a marked word, swap in Qwen4's pre-tokenizer.

    Accepts an mlx-lm TokenizerWrapper or a transformers tokenizer (e.g. `processor.tokenizer`).
    """
    if model_type not in _QWEN4_MODEL_TYPES:
        return
    # TokenizerWrapper forwards attribute lookups to the wrapped transformers tokenizer.
    backend = getattr(tokenizer, "backend_tokenizer", None)
    if backend is None:
        logger.info(f"Tokenizer is of type {type(tokenizer)}. Skipping Qwen4 fix.")
        return
    if not _splits_marked_words(backend):
        return

    try:
        backend.pre_tokenizer = pre_tokenizers.Sequence(
            [
                pre_tokenizers.Split(
                    Regex(QWEN4_PRETOKENIZE_REGEX), behavior="isolated", invert=False
                ),
                pre_tokenizers.ByteLevel(
                    add_prefix_space=False, trim_offsets=False, use_regex=False
                ),
            ]
        )
    except Exception:
        logger.warning(f"Failed to fix Qwen4 tokenizer: {traceback.format_exc()}.")
        return

    if _splits_marked_words(backend):
        logger.warning("Qwen4 tokenizer could not be fixed.")
        return

    logger.info("Replaced Qwen3.5 pre-tokenizer with Qwen4's.")


def _splits_marked_words(backend) -> bool:
    pre_tokenizer = backend.pre_tokenizer
    if pre_tokenizer is None:
        return False
    return len(pre_tokenizer.pre_tokenize_str(_MARKED_WORD)) > 1
