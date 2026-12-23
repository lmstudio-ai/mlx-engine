from contextlib import closing
from pathlib import Path
from queue import Queue
from types import SimpleNamespace

import mlx.core as mx
import mlx_vlm
import pytest
from PIL import Image
from mlx_vlm.models.base import InputEmbeddingsFeatures
from mlx_vlm.models.gemma3 import language as gemma3_language
from mlx_vlm.models.gemma3.config import TextConfig
from mlx_vlm.models.gemma3.language import LanguageModel

import mlx_engine.model_kit.batched_vision.model_kit as model_kit_module
from mlx_engine.model_kit.batched_vision.model_kit import (
    BatchedVisionModelKit,
    _requires_global_no_chunked_prefill,
    _restore_splits_gemma4_image_span,
)
from mlx_engine.model_kit.batched_vision.prefill_plan import (
    PrefillPlan,
    PrefillSegment,
)
from mlx_engine.model_kit.batched_vision.prompt_cache.coordinator import (
    RestoredPromptCache,
)
from mlx_engine.model_kit.batched_vision.prompt_cache.types import (
    PromptImageSpan,
)
from mlx_engine.model_kit.batched_vision.prompt_inputs import PreparedPrompt
from mlx_engine.model_kit.batched_vision.request_lifecycle import (
    GenerationRequest,
    PreparedInsert,
)
from mlx_engine.utils.prompt_progress_events import PromptProgressBeginEvent
from tests.patched_model_test_utils import get_real_model_path, max_abs_diff


def test_global_no_chunked_prefill_exempts_gemma4_visual_policy():
    model = SimpleNamespace(no_chunked_prefill=True)

    assert not _requires_global_no_chunked_prefill(model, "gemma4_unified")
    assert not _requires_global_no_chunked_prefill(model, "gemma4_unified_text")
    assert not _requires_global_no_chunked_prefill(
        model,
        "gemma4",
        uses_bidirectional_visual_attention=True,
    )
    assert _requires_global_no_chunked_prefill(model, "gemma4")
    assert _requires_global_no_chunked_prefill(model, "gemma4_text")


def test_global_no_chunked_prefill_stays_disabled_without_model_flag():
    model = SimpleNamespace(no_chunked_prefill=False)

    assert not _requires_global_no_chunked_prefill(model, "gemma4")


def test_gemma4_restore_conflict_only_rejects_split_image_span():
    image_spans = [PromptImageSpan(start=200, end=700, image_hash="image")]

    assert not _restore_splits_gemma4_image_span(
        model_type="gemma4_unified",
        cached_prefix_len=199,
        image_spans=image_spans,
    )
    assert not _restore_splits_gemma4_image_span(
        model_type="gemma4_unified",
        cached_prefix_len=200,
        image_spans=image_spans,
    )
    assert _restore_splits_gemma4_image_span(
        model_type="gemma4_unified",
        cached_prefix_len=201,
        image_spans=image_spans,
    )
    assert _restore_splits_gemma4_image_span(
        model_type="gemma4",
        cached_prefix_len=201,
        image_spans=image_spans,
        uses_bidirectional_visual_attention=True,
    )
    assert not _restore_splits_gemma4_image_span(
        model_type="gemma4",
        cached_prefix_len=201,
        image_spans=image_spans,
    )


def test_load_model_forces_no_trust_remote_code(monkeypatch, tmp_path):
    loaded_model = SimpleNamespace()
    call = {}

    def fake_load_model(model_path, **kwargs):
        call["model_path"] = model_path
        call["kwargs"] = kwargs
        return loaded_model

    monkeypatch.setattr(
        model_kit_module.mlx_vlm.utils,
        "load_model",
        fake_load_model,
    )
    monkeypatch.setattr(
        model_kit_module,
        "patch_loaded_gemma4_model",
        lambda model: call.setdefault("patched_model", model),
    )
    monkeypatch.setattr(model_kit_module.mx, "synchronize", lambda: None)
    monkeypatch.setattr(model_kit_module.mx, "clear_cache", lambda: None)
    monkeypatch.setattr(
        model_kit_module,
        "fit_batched_vlm_context_result",
        lambda **_kwargs: None,
    )

    kit = object.__new__(BatchedVisionModelKit)
    kit._shutdown = SimpleNamespace(is_set=lambda: True)
    kit._model_path = tmp_path
    kit._trust_remote_code = True
    kit._auto_fit_context = True
    kit.model_type = "other_vlm"
    kit._uses_gemma4_bidirectional_visual_attention = False
    kit.prefill_step_size = 2_048

    kit._load_model()

    assert kit.model is loaded_model
    assert call["model_path"] == tmp_path
    assert call["kwargs"] == {"lazy": False, "trust_remote_code": False}
    assert call["patched_model"] is loaded_model


def test_insert_reports_full_prepared_prompt_length(monkeypatch):
    class FakeBatchGenerator:
        def insert(self, *_args, **_kwargs):
            return 7

    monkeypatch.setattr(
        model_kit_module,
        "build_prompt_kwargs",
        lambda *_args, **_kwargs: {"inputs_embeds": "embeddings"},
    )
    monkeypatch.setattr(
        model_kit_module,
        "build_prefix_cache_chunks",
        lambda *_args, **_kwargs: [],
    )
    monkeypatch.setattr(
        model_kit_module,
        "first_unsaved_prefix_cache_chunk_index",
        lambda *_args, **_kwargs: 0,
    )

    request = GenerationRequest(
        rqueue=Queue(),
        prompt_tokens=[1],
        request_id="request",
        images_b64=None,
        sampler=lambda logits: logits,
        logits_processors=[],
        top_logprobs=0,
        max_tokens=1,
    )
    prepared = PreparedInsert(
        request=request,
        prepared_prompt=PreparedPrompt(
            prompt_input_ids=[1, 2, 3],
            raw_inputs=None,
            image_spans=[],
        ),
        restored=None,
    )
    kit = object.__new__(BatchedVisionModelKit)
    kit._shutdown = SimpleNamespace(is_set=lambda: True)
    kit.model = SimpleNamespace(no_chunked_prefill=False)
    kit.model_type = "other_vlm"
    kit._uses_gemma4_bidirectional_visual_attention = False
    kit._context_fit_result = None
    kit._vision_feature_memoizer = None
    kit._prompt_cache_coordinator = SimpleNamespace(
        save_prompt_cache_snapshot=lambda *_args, **_kwargs: None
    )
    kit._prompt_cache_store = SimpleNamespace(can_store_records=lambda: False)
    kit._new_detokenizer = lambda: object()
    active = {}

    kit._insert_prepared_request(FakeBatchGenerator(), prepared, active)

    progress = request.rqueue.get_nowait()
    assert isinstance(progress, PromptProgressBeginEvent)
    assert progress.total_prompt_tokens == 3
    assert progress.cached_tokens == 0
    assert active[7].request_id == "request"


def test_generate_fatal_error_preserves_state_for_exception_propagation(monkeypatch):
    class FakeBatchGenerator:
        def __init__(self):
            self.closed = False

        def close(self):
            self.closed = True

    class FakeController:
        instance = None

        def __init__(self, **kwargs):
            FakeController.instance = self
            self.cancelled = False

        def drain_generation_events(self, timeout):
            pass

        def insert_ready_requests(self):
            pass

        def admit_pending_requests(self):
            pass

        def step_generation(self):
            raise RuntimeError("decode failed")

        def cancel_all_requests(self):
            self.cancelled = True

    monkeypatch.setattr(
        model_kit_module,
        "install_mlx_compile_cache_cleanup_for_thread",
        lambda: None,
    )
    monkeypatch.setattr(model_kit_module, "set_seed", lambda seed: None)
    monkeypatch.setattr(model_kit_module.mx, "synchronize", lambda: None)
    monkeypatch.setattr(model_kit_module.mx, "clear_cache", lambda: None)
    monkeypatch.setattr(model_kit_module.gc, "collect", lambda: None)
    monkeypatch.setattr(model_kit_module, "GenerationThreadController", FakeController)

    batch_generator = FakeBatchGenerator()
    kit = object.__new__(BatchedVisionModelKit)
    kit._seed = 0
    kit.model = SimpleNamespace()
    kit._shutdown = SimpleNamespace(is_set=lambda: False, set=lambda: None)
    kit._generation_thread = None
    kit._startup_complete = SimpleNamespace(set=lambda: None)
    kit._make_batch_generator = lambda: batch_generator
    kit._requests = Queue()
    kit._max_seq_nums = 1
    kit._cache_io_thread = SimpleNamespace(
        enqueue_restore=lambda request: None,
        close=lambda: None,
    )
    kit._insert_prepared_request = lambda *args: None
    kit._emit_response = lambda *args: None
    kit._finish_response = lambda *args: None
    kit._prompt_cache_coordinator = SimpleNamespace(clear_hot_prompt_cache=lambda: None)
    kit._vision_feature_memoizer = SimpleNamespace(clear=lambda: None)
    kit.processor = None
    kit.tokenizer = None
    kit.detokenizer = None

    with pytest.raises(RuntimeError, match="decode failed"):
        kit._generate()

    assert FakeController.instance is not None
    assert not FakeController.instance.cancelled
    assert batch_generator.closed
    assert kit._generation_thread_state is not None


def test_load_model_stores_context_fit_before_startup(monkeypatch, tmp_path):
    loaded_model = SimpleNamespace()
    fitted_context_length = 65_536
    calls = {}

    monkeypatch.setattr(
        model_kit_module.mlx_vlm.utils,
        "load_model",
        lambda *_args, **_kwargs: loaded_model,
    )
    monkeypatch.setattr(
        model_kit_module,
        "patch_loaded_gemma4_model",
        lambda _model: None,
    )
    monkeypatch.setattr(model_kit_module.mx, "synchronize", lambda: None)
    monkeypatch.setattr(model_kit_module.mx, "clear_cache", lambda: None)

    def fake_fit_context(**kwargs):
        calls["fit"] = kwargs
        return SimpleNamespace(context_length=fitted_context_length)

    monkeypatch.setattr(
        model_kit_module,
        "fit_batched_vlm_context_result",
        fake_fit_context,
    )
    kit = object.__new__(BatchedVisionModelKit)
    kit._shutdown = SimpleNamespace(is_set=lambda: True)
    kit._model_path = tmp_path
    kit.model_type = "other_vlm"
    kit._uses_gemma4_bidirectional_visual_attention = False
    kit.prefill_step_size = 2_048
    kit._auto_fit_context = True
    kit._prompt_cache_store = SimpleNamespace(
        ensure_max_kv_size=lambda max_kv_size: calls.update(
            disk_cache_max_kv_size=max_kv_size
        )
    )

    kit._load_model()

    assert kit.effective_context_length == fitted_context_length
    assert calls["fit"] == {"model": loaded_model, "prefill_step_size": 2_048}
    assert calls["disk_cache_max_kv_size"] == fitted_context_length


def test_load_model_skips_context_fit_when_disabled(monkeypatch, tmp_path, caplog):
    loaded_model = SimpleNamespace()
    monkeypatch.setattr(
        model_kit_module.mlx_vlm.utils,
        "load_model",
        lambda *_args, **_kwargs: loaded_model,
    )
    monkeypatch.setattr(
        model_kit_module,
        "patch_loaded_gemma4_model",
        lambda _model: None,
    )
    monkeypatch.setattr(model_kit_module.mx, "synchronize", lambda: None)
    monkeypatch.setattr(model_kit_module.mx, "clear_cache", lambda: None)

    def unexpected_fit(**_kwargs):
        pytest.fail("context fitting should be skipped")

    monkeypatch.setattr(
        model_kit_module,
        "fit_batched_vlm_context_result",
        unexpected_fit,
    )
    caplog.set_level("INFO")

    kit = object.__new__(BatchedVisionModelKit)
    kit._shutdown = SimpleNamespace(is_set=lambda: True)
    kit._model_path = tmp_path
    kit.model_type = "other_vlm"
    kit._uses_gemma4_bidirectional_visual_attention = False
    kit.prefill_step_size = 2_048
    kit._auto_fit_context = False

    kit._load_model()

    assert kit.effective_context_length is None
    assert "auto-fit disabled" in caplog.text


def test_request_admission_builds_and_passes_prefill_plan_once(monkeypatch):
    prompt_tokens = [10, 11, 12, 13, 14, 15]
    plan = PrefillPlan(
        prompt_context_length=len(prompt_tokens),
        segments=(
            PrefillSegment(
                end_context_length=len(prompt_tokens),
                step_size=2_048,
            ),
        ),
    )
    planner_calls = []
    inserted = {}

    class FakeBatchGenerator:
        def insert(self, prompt, **kwargs):
            inserted["prompt"] = prompt
            inserted.update(kwargs)
            return 7

    monkeypatch.setattr(
        model_kit_module,
        "build_prompt_kwargs",
        lambda *_args, **_kwargs: {"inputs_embeds": "embeddings"},
    )

    kit = object.__new__(BatchedVisionModelKit)
    kit._shutdown = SimpleNamespace(is_set=lambda: True)
    kit.model = SimpleNamespace(no_chunked_prefill=False)
    kit.model_type = "qwen3_5"
    kit._uses_gemma4_bidirectional_visual_attention = False
    kit._context_fit_result = SimpleNamespace(
        make_request_prefill_plan=lambda **kwargs: (
            planner_calls.append(kwargs) or plan
        )
    )
    kit._prompt_cache_store = SimpleNamespace(can_store_records=lambda: False)
    kit._prompt_cache_coordinator = SimpleNamespace()
    kit._vision_feature_memoizer = SimpleNamespace()
    kit._new_detokenizer = lambda: SimpleNamespace()

    response_queue = Queue()
    request = SimpleNamespace(
        rqueue=response_queue,
        max_tokens=16,
        top_logprobs=0,
        sampler=object(),
        logits_processors=[],
        request_id="request",
    )
    prepared_insert = SimpleNamespace(
        request=request,
        prepared_prompt=SimpleNamespace(
            prompt_input_ids=prompt_tokens,
            image_spans=[],
        ),
        restored=None,
    )
    active = {}

    kit._insert_prepared_request(FakeBatchGenerator(), prepared_insert, active)

    assert planner_calls == [{"prompt_context_length": len(prompt_tokens)}]
    assert inserted["prompt"] == prompt_tokens
    assert inserted["inputs_embeds"] == "embeddings"
    assert inserted["prefill_plan"] is plan
    assert active[7].request_id == "request"


def test_gemma3_text_only_cache_reuses_shortened_placeholder_run(monkeypatch):
    create_mask = gemma3_language.create_attention_mask

    def causal_mask(*args, **kwargs):
        assert not kwargs["return_array"]
        return create_mask(*args, **kwargs)

    monkeypatch.setattr(gemma3_language, "create_attention_mask", causal_mask)
    image_token_id = 8
    mx.random.seed(0)
    language_model = LanguageModel(
        TextConfig(
            model_type="gemma3_text",
            hidden_size=16,
            num_hidden_layers=2,
            intermediate_size=32,
            num_attention_heads=2,
            num_key_value_heads=1,
            head_dim=8,
            vocab_size=16,
            sliding_window_pattern=1,
        ),
        image_token_index=image_token_id,
    )
    kit = object.__new__(BatchedVisionModelKit)
    kit._shutdown = SimpleNamespace(is_set=lambda: True)
    kit.model = SimpleNamespace(
        language_model=language_model,
        get_input_embeddings=lambda ids: InputEmbeddingsFeatures(
            inputs_embeds=language_model.model.embed_tokens(ids)
        ),
    )
    kit.model_type = "gemma3"
    kit._uses_gemma4_bidirectional_visual_attention = False
    kit._context_fit_result = None
    kit._vision_feature_memoizer = None
    kit._prompt_cache_store = SimpleNamespace(can_store_records=lambda: False)
    kit._new_detokenizer = object

    def run(tokens, restored=None):
        scores = []

        def sample(logprobs):
            scores.append(logprobs)
            return mx.argmax(logprobs, axis=-1)

        request = GenerationRequest(Queue(), tokens, "request", None, sample, [], 0, 1)
        prompt = PreparedPrompt(tokens, raw_inputs=None, image_spans=[])
        with closing(
            model_kit_module.LocalVlmBatchGenerator(
                language_model, stop_criteria=lambda _: False, prefill_step_size=4
            )
        ) as generator:
            kit._insert_prepared_request(
                generator, PreparedInsert(request, prompt, restored), {}
            )
            if restored is not None:
                assert (
                    request.rqueue.get_nowait().cached_tokens
                    == restored.cached_prefix_len
                )
            for _ in range(len(tokens) + 1):
                _, responses = generator.next()
                if responses:
                    return scores[0], responses[0].prompt_cache
        pytest.fail("Generation did not complete")

    prefix = [1, 2, image_token_id, image_token_id]
    _, cache = run(prefix + [image_token_id, image_token_id, 3])
    for layer in cache:
        layer.trim(layer.offset - len(prefix))
    restored = RestoredPromptCache(len(prefix), cache, rope_deltas=None)
    cold, _ = run(prefix + [4])
    warm, _ = run(prefix + [4], restored)

    assert mx.allclose(warm, cold, atol=1e-5, rtol=1e-5).item()


@pytest.mark.heavy
def test_gemma3_prefill_matches_one_shot_when_step_would_split_image(monkeypatch):
    model, processor = mlx_vlm.load(
        get_real_model_path("mlx-community/gemma-3-4b-it-4bit")
    )
    image_token_id = model.config.image_token_index
    image = Path(__file__).resolve().parents[1] / "demo-data" / "toucan.jpeg"
    with Image.open(image) as source:
        raw = mlx_vlm.prepare_inputs(
            processor=processor,
            images=[source.convert("RGB")],
            prompts="<start_of_image>\nDescribe this image briefly.",
            image_token_index=image_token_id,
        )
    tokens = raw["input_ids"][0].tolist()
    start = tokens.index(image_token_id)
    end = len(tokens) - tokens[::-1].index(image_token_id)
    interior = (start + end) // 2
    assert start < interior < end < len(tokens) - 1
    prompt = PreparedPrompt(tokens, raw, [PromptImageSpan(start, end, "image")])

    kit = object.__new__(BatchedVisionModelKit)
    kit._shutdown = SimpleNamespace(is_set=lambda: True)
    kit.model = model
    kit.model_type = "gemma3"
    kit._uses_gemma4_bidirectional_visual_attention = False
    kit._context_fit_result = None
    kit._vision_feature_memoizer = None
    kit._prompt_cache_store = SimpleNamespace(can_store_records=lambda: False)
    kit._new_detokenizer = object

    def run(step):
        scores = []

        def capture(_tokens, logits):
            scores.append(logits.astype(mx.float32))
            return logits

        request = GenerationRequest(
            Queue(),
            tokens,
            "request",
            None,
            lambda x: mx.argmax(x, axis=-1),
            [capture],
            0,
            1,
        )
        with closing(
            model_kit_module.LocalVlmBatchGenerator(
                model.language_model,
                stop_criteria=lambda _: False,
                prefill_step_size=step,
            )
        ) as generator:
            kit._insert_prepared_request(
                generator, PreparedInsert(request, prompt, None), {}
            )
            for _ in range(len(tokens) + 1):
                generator.next()
                if scores:
                    mx.eval(scores[0])
                    return scores[0]
        pytest.fail("Generation did not complete")

    one_shot = run(None)
    control_error = max_abs_diff(run(end), one_shot)
    # Safe chunking can still introduce low-precision kernel differences.
    tolerance = 2 * control_error + 0.1
    global_masks = []
    create_mask = gemma3_language.create_attention_mask

    def record_mask(*args, **kwargs):
        mask = create_mask(*args, **kwargs)
        if kwargs["window_size"] is None:
            global_masks.append(isinstance(mask, mx.array))
        return mask

    monkeypatch.setattr(gemma3_language, "create_attention_mask", record_mask)
    assert max_abs_diff(run(interior), one_shot) <= tolerance
    # Only the image chunk needs a dense global mask.
    assert global_masks == [False, True, False]


def test_request_admission_rejects_oversized_prepared_prompt_without_insert():
    error = ValueError("prepared prompt exceeds fitted context")
    response_queue = Queue()
    kit = object.__new__(BatchedVisionModelKit)
    kit._shutdown = SimpleNamespace(is_set=lambda: True)
    kit._context_fit_result = SimpleNamespace(
        make_request_prefill_plan=lambda **_kwargs: (_ for _ in ()).throw(error)
    )
    prepared_insert = SimpleNamespace(
        request=SimpleNamespace(rqueue=response_queue),
        prepared_prompt=SimpleNamespace(
            prompt_input_ids=list(range(10)),
            image_spans=[],
        ),
        restored=None,
    )

    kit._insert_prepared_request(
        SimpleNamespace(insert=lambda *_args, **_kwargs: pytest.fail("insert called")),
        prepared_insert,
        {},
    )

    assert response_queue.get_nowait() is error


def test_load_model_skips_context_fit_for_unchunked_prefill(
    monkeypatch, tmp_path, caplog
):
    loaded_model = SimpleNamespace(no_chunked_prefill=True)
    monkeypatch.setattr(
        model_kit_module.mlx_vlm.utils,
        "load_model",
        lambda *_args, **_kwargs: loaded_model,
    )
    monkeypatch.setattr(
        model_kit_module,
        "patch_loaded_gemma4_model",
        lambda _model: None,
    )
    monkeypatch.setattr(model_kit_module.mx, "synchronize", lambda: None)
    monkeypatch.setattr(model_kit_module.mx, "clear_cache", lambda: None)

    def unexpected_fit(**_kwargs):
        pytest.fail("context fitting should be skipped")

    monkeypatch.setattr(
        model_kit_module,
        "fit_batched_vlm_context_result",
        unexpected_fit,
    )
    caplog.set_level("INFO")

    kit = object.__new__(BatchedVisionModelKit)
    kit._shutdown = SimpleNamespace(is_set=lambda: True)
    kit._model_path = tmp_path
    kit.model_type = "falcon_ocr"
    kit._uses_gemma4_bidirectional_visual_attention = False
    kit.prefill_step_size = 2_048
    kit._auto_fit_context = True

    kit._load_model()

    assert kit.effective_context_length is None
    assert "requires unchunked prefill" in caplog.text
