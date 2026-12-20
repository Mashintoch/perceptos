"""SigLIP 2 base/16-224 zero-shot classification and moderation categories (ONNX, fp32).

Image tower: 224x224 bilinear, rescaled to [-1, 1] (the export's preprocessor config).
Text tower: Gemma tokenizer, lower-cased, padded to 64 tokens.

Two scoring modes:

* ``softmax`` (default): choose-one classification. ``exp(logit_scale) * cos`` is
  normalised over the candidate labels, so the scores sum to 1.
* ``sigmoid``: multi-label. SigLIP is trained with a sigmoid loss, so
  ``sigmoid(exp(logit_scale) * cos + logit_bias)`` is an independent probability per label,
  unaffected by the other labels. These native scores are conservative: a clear street
  photo scores about 0.007 for "a city street" (checked against onnx-community's combined
  model), so treat them as relative evidence, not as "0.9 means 90 % sure". `LOGIT_SCALE` and `LOGIT_BIAS` are the checkpoint's learned values
(they are not part of the split ONNX towers).

Memory. The text tower is 1.13 GB, 786 MB of it the 256k-token embedding table. So:

* The text tower loads lazily. The fixed labels and the moderation prompts are embedded
  once and cached next to the model (`precompute()`, run by ``perceptos models pull``), so
  default classify and moderate calls never load it; only custom labels do.
* When it loads, the table is moved out of the ONNX file into a ``.npy`` file
  (`onnx_split`, once, derived from the pinned file) that is memory-mapped: the OS pages in
  only the rows of tokens actually used. Outputs are bit-identical to the original file.
"""

from __future__ import annotations

import hashlib
import logging
import threading
from collections import OrderedDict
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any, Protocol, cast

import numpy as np

from perceptos import models
from perceptos.backend.runners import _ort
from perceptos.backend.runners.base import Runner
from perceptos.backend.runners.labels import (
    FIXED_LABELS,
    MODERATION_PROMPTS,
    PROMPT_TEMPLATE,
)
from perceptos.backend.runners.onnx_split import SplitError, split_embedding
from perceptos.foundation.errors import BackendUnavailableError, ValidationError

#: Learned parameters of google/siglip2-base-patch16-224 at revision
#: 75de2d55ec2d0b4efc50b3e9ad70dba96a7b2fa2 (model.safetensors: logit_scale = 4.724453,
#: stored as a log; logit_bias = -16.771725).
LOGIT_SCALE = float(np.exp(4.724453449249268))
LOGIT_BIAS = -16.771724700927734
MODES = ("softmax", "sigmoid")
MAX_TOKENS = 64
PAD_TOKEN = "<pad>"
MAX_CUSTOM_LABELS = 100
_TEXT_CACHE = 4096

logger = logging.getLogger(__name__)


class _HasIds(Protocol):
    @property
    def ids(self) -> list[int]: ...


class _LegacyTokenizer(Protocol):
    """The part of the tokenizers 0.x ``Tokenizer`` used here; 1.0 removed it."""

    def token_to_id(self, token: str) -> int | None: ...
    def enable_padding(self, *, length: int, pad_id: int, pad_token: str) -> None: ...
    def enable_truncation(self, max_length: int) -> None: ...
    def encode_batch(self, inputs: list[str]) -> list[_HasIds]: ...


class TextTokenizer:
    """The text tower's tokenizer: ids padded and truncated to exactly `max_tokens`.

    Works with tokenizers 0.x and 1.x, which give identical ids for SigLIP's
    ``tokenizer.json``. 1.0 split the API: ``Tokenizer`` is only edited, ``compile()``
    returns the ``CompiledTokenizer`` that encodes, and padding and truncation are
    ``Padding``/``Truncation`` values instead of ``enable_*()`` calls.
    """

    def __init__(self, path: Path, max_tokens: int = MAX_TOKENS) -> None:
        try:
            from tokenizers import Tokenizer
        except ImportError as exc:
            raise BackendUnavailableError(
                "the tokenizers package is missing; it is part of the base install: pip install perceptos"
            ) from exc
        tokenizer = Tokenizer.from_file(str(path))
        self._encode: Callable[[list[str]], Sequence[_HasIds]]
        if hasattr(tokenizer, "compile"):  # tokenizers >= 1.0
            from tokenizers import Padding, Truncation

            compiled = tokenizer.compile()  # ~1.6 s for the 256k vocab: once, not per setting
            pad_id = compiled.token_to_id(PAD_TOKEN)
            padding = Padding(length=max_tokens, pad_id=0 if pad_id is None else pad_id, pad_token=PAD_TOKEN)
            truncation = Truncation(max_length=max_tokens)
            self._encode = lambda texts: compiled.encode_batch(texts, padding=padding, truncation=truncation)
        else:  # tokenizers 0.x
            legacy = cast(_LegacyTokenizer, tokenizer)
            pad_id = legacy.token_to_id(PAD_TOKEN)
            legacy.enable_padding(length=max_tokens, pad_id=0 if pad_id is None else pad_id, pad_token=PAD_TOKEN)
            legacy.enable_truncation(max_length=max_tokens)
            self._encode = legacy.encode_batch

    def encode_batch(self, texts: list[str]) -> Sequence[_HasIds]:
        """One encoding per text, in order; each has exactly `max_tokens` ids."""
        return self._encode(texts)


class SiglipRunner(Runner):
    """SigLIP 2 image and text towers."""

    def _load(self, paths: dict[str, Path]) -> None:
        vision = next(p for n, p in paths.items() if n.startswith("vision") and n.endswith(".onnx"))
        text = next(p for n, p in paths.items() if n.startswith("text") and n.endswith(".onnx"))
        self._sess_vision = _ort.session(vision)
        # Cached label embeddings depend on the text tower: key them by its pinned SHA-256.
        text_file = next(f for f in self.spec.files if f.name == text.name)
        self._text_key = (models.expected_sha256(self.spec, text_file) or text.name)[:12]
        self._text_path = text
        self._tokenizer = TextTokenizer(paths["tokenizer.json"])
        self._vision_out = _output_name(self._sess_vision)
        self._cache_dir = vision.parent
        self._text_cache: OrderedDict[str, np.ndarray] = OrderedDict()
        self._text_lock = threading.Lock()
        self._fixed: np.ndarray | None = None
        self._moderation: dict[str, np.ndarray] | None = None
        self._sess_text: Any = None  # loaded by _text_tower() on the first custom label
        self._table: np.ndarray | None = None

    # ------------------------------------------------------------ text tower
    def _split_paths(self) -> tuple[Path, Path]:
        return (self._cache_dir / f"text_body-{self._text_key}.onnx",
                self._cache_dir / f"token_embedding-{self._text_key}.npy")

    def prepare_text_split(self) -> bool:
        """Derive the text tower without its table, and the table as ``.npy`` (once)."""
        self.load()
        body, table = self._split_paths()
        if body.is_file() and table.is_file():
            return True
        try:
            split_embedding(self._text_path, body, table)
            return True
        except (SplitError, OSError) as exc:
            logger.warning("SigLIP: could not split the embedding table (%s); loading the whole text tower", exc)
            return False

    def _text_tower(self) -> Any:
        """The text session, loaded on first use (custom labels, or building a cache)."""
        if self._sess_text is not None:
            return self._sess_text
        with self._lock:
            if self._sess_text is None:
                body, table = self._split_paths()
                if self.prepare_text_split():
                    sess = _ort.session(body)
                    self._table = np.load(table, mmap_mode="r")
                else:
                    sess = _ort.session(self._text_path)
                self._text_inputs = [i.name for i in sess.get_inputs()]
                self._text_out = _output_name(sess)
                self._sess_text = sess
        return self._sess_text

    def text_tower_loaded(self) -> bool:
        return self._loaded and self._sess_text is not None

    def _run_text(self, ids: np.ndarray) -> np.ndarray:
        sess = self._text_tower()
        feed: dict[str, np.ndarray] = {}
        for name in self._text_inputs:
            if name == "input_ids":
                feed[name] = ids
            else:  # the embedding table's rows, gathered from the memory-mapped .npy
                assert self._table is not None
                feed[name] = np.asarray(self._table[ids])
        out: np.ndarray = sess.run([self._text_out], feed)[0]
        return out

    def _unload(self) -> None:
        super()._unload()
        self._table = None

    # ------------------------------------------------------------ embeddings
    def image_embedding(self, pil: Any) -> np.ndarray:
        self.load()
        x = _ort.to_chw(pil, (224, 224), _ort.HALF, _ort.HALF)
        emb = self._sess_vision.run([self._vision_out], {"pixel_values": x})[0][0]
        out: np.ndarray = emb / (np.linalg.norm(emb) + 1e-12)
        return out

    def text_embeddings(self, texts: list[str]) -> np.ndarray:
        self.load()
        found: dict[str, np.ndarray] = {}
        with self._text_lock:
            for text in texts:
                if text in self._text_cache:
                    found[text] = self._text_cache[text]
        missing = [t for t in dict.fromkeys(texts) if t not in found]
        if missing:
            ids = np.asarray([e.ids for e in self._tokenizer.encode_batch([t.lower() for t in missing])], np.int64)
            out = self._run_text(ids)
            out = out / (np.linalg.norm(out, axis=1, keepdims=True) + 1e-12)
            with self._text_lock:
                for text, emb in zip(missing, out):
                    found[text] = emb
                    self._text_cache[text] = emb
                while len(self._text_cache) > _TEXT_CACHE:
                    self._text_cache.popitem(last=False)
        return np.stack([found[t] for t in texts])

    def _cached_embeddings(self, kind: str, prompts: list[str]) -> np.ndarray:
        """Embeddings of `prompts`, cached on disk (keyed by the text tower and the prompts)."""
        key = hashlib.sha256("\n".join([self._text_key, *prompts]).encode()).hexdigest()[:16]
        path = self._cache_dir / f"{kind}-{key}.npy"
        if path.is_file():
            emb = np.load(path)
        else:
            emb = np.concatenate([self.text_embeddings(prompts[i:i + 64]) for i in range(0, len(prompts), 64)])
            try:
                np.save(path, emb)
            except OSError:
                pass
        out: np.ndarray = emb.astype(np.float32)
        return out

    def _fixed_embeddings(self) -> np.ndarray:
        self.load()
        if self._fixed is None:
            self._fixed = self._cached_embeddings(
                "fixed-labels", [PROMPT_TEMPLATE.format(label) for label in FIXED_LABELS]
            )
        return self._fixed

    def _moderation_embeddings(self) -> dict[str, np.ndarray]:
        self.load()
        if self._moderation is None:
            flat = [p for prompts in MODERATION_PROMPTS.values() for p in prompts]
            emb = self._cached_embeddings("moderation-prompts", flat)
            out, i = {}, 0
            for category, prompts in MODERATION_PROMPTS.items():
                out[category] = emb[i:i + len(prompts)]
                i += len(prompts)
            self._moderation = out
        return self._moderation

    # ----------------------------------------------------------------- tasks
    def classify(
        self,
        pil: Any,
        *,
        top_k: int = 5,
        labels: list[str] | None = None,
        mode: str = "softmax",
        image_emb: np.ndarray | None = None,
    ) -> list[tuple[str, float]]:
        if mode not in MODES:
            raise ValidationError(f"mode must be one of {MODES}")
        if labels:
            if len(labels) > MAX_CUSTOM_LABELS:
                raise ValidationError(f"at most {MAX_CUSTOM_LABELS} custom labels")
            names = [str(label).strip() for label in labels]
            if any(not n for n in names):
                raise ValidationError("labels must be non-empty strings")
            text = self.text_embeddings([PROMPT_TEMPLATE.format(n) for n in names])
        else:
            names = list(FIXED_LABELS)
            text = self._fixed_embeddings()
        img = self.image_embedding(pil) if image_emb is None else image_emb
        logits = (text @ img) * LOGIT_SCALE
        probs = _ort.sigmoid(logits + LOGIT_BIAS) if mode == "sigmoid" else _ort.softmax(logits)
        order = np.argsort(-probs)[: max(1, min(int(top_k), len(names)))]
        return [(names[i], float(probs[i])) for i in order]

    def moderation_scores(self, pil: Any, *, image_emb: np.ndarray | None = None) -> dict[str, float]:
        """Native sigmoid probability per category: the best-matching prompt of its ensemble."""
        img = self.image_embedding(pil) if image_emb is None else image_emb
        scores: dict[str, float] = {}
        for category, emb in self._moderation_embeddings().items():
            sim = float(np.max(emb @ img))
            scores[category] = float(_ort.sigmoid(np.asarray(sim * LOGIT_SCALE + LOGIT_BIAS)))
        return scores

    def precompute(self) -> None:
        """Cache the fixed-label and moderation-prompt embeddings and split the text tower
        (for image builds), then drop the text tower again: serving the defaults never needs it."""
        self.load()
        self.prepare_text_split()
        self._fixed_embeddings()
        self._moderation_embeddings()
        self._sess_text = None
        self._table = None


def _output_name(sess: Any) -> str:
    names = [o.name for o in sess.get_outputs()]
    return "pooler_output" if "pooler_output" in names else names[-1]
