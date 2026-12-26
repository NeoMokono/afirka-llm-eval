"""Model adapters: one small interface (`generate`, `score_choices`, `metadata`) that benchmarks
call, so adding another inference backend never touches benchmark code.

Benchmarks hand the adapter *task text* (the user turn). The adapter decides how the model sees it
(chat template or raw completion) and returns the exact string it fed to the model, which is what
gets stored in the per-example records.
"""

from __future__ import annotations

import hashlib
import os
import platform
import random
import re
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Protocol

import yaml


@dataclass
class Generation:
    text: str                 # decoded model output (stop strings removed)
    rendered_prompt: str      # exact string tokenised and sent to the model
    n_new_tokens: int = 0
    truncated: bool = False   # hit max_new_tokens without finishing
    notes: list[str] = field(default_factory=list)   # adapter-level warnings, copied to the record


@dataclass
class Scored:
    logprobs: list[float]     # log P(choice | prompt), one per choice, same order as the request
    rendered_prompt: str      # context the choices were scored against
    notes: list[str] = field(default_factory=list)


class ModelAdapter(Protocol):
    id: str
    synthetic: bool

    def generate(
        self, prompts: Sequence[str], max_new_tokens: int, stop: Sequence[str] = ()
    ) -> list[Generation]: ...

    def score_choices(
        self, prompts: Sequence[str], choices: Sequence[Sequence[str]]
    ) -> list[Scored]: ...

    def metadata(self) -> dict[str, Any]: ...


# ----------------------------------------------------------------------------- configuration

MODEL_KEYS = {
    "type", "model", "revision", "adapter", "merge_adapter", "chat", "system_prompt",
    "chat_template_kwargs", "dtype", "batch_size", "max_length", "role", "description",
    "training", "deviations", "license", "languages_note", "trust_remote_code", "tokenizer",
    "seed", "skill",  # mock only
}


def load_models_config(path: str | Path) -> dict[str, dict[str, Any]]:
    with open(path, encoding="utf-8") as f:
        cfg = yaml.safe_load(f) or {}
    models = cfg.get("models", {})
    for name, spec in models.items():
        unknown = set(spec) - MODEL_KEYS
        if unknown:
            raise ValueError(f"models.yaml: model {name!r} has unknown keys {sorted(unknown)}")
        if "model" not in spec and spec.get("type", "hf") == "hf":
            raise ValueError(f"models.yaml: model {name!r} needs a `model` (HF id or local path)")
    return models


LOCK_PATH = Path(__file__).resolve().parents[2] / "configs" / "models.lock.yaml"


def locked_revision(repo: str, requested: str | None = None, lock_path: str | Path = LOCK_PATH) -> str:
    """Commit SHA pinned for a hub repo in models.lock.yaml, the only source of model revisions."""
    with open(lock_path, encoding="utf-8") as f:
        entries = yaml.safe_load(f)["models"].values()
    for e in entries:
        if repo in (e["repo_id"], e["resolved_repo_id"]):
            if requested and requested != e["sha"]:
                raise ValueError(f"{repo}: revision {requested} conflicts with {e['sha']} in {lock_path}; "
                                 "remove `revision` from the model config")
            return e["sha"]
    raise ValueError(f"{repo}: not pinned in {lock_path}; add it there before evaluating")


def load_model(name: str, spec: dict[str, Any]) -> ModelAdapter:
    kind = spec.get("type", "hf")
    if kind == "hf":
        return HFModel(name, spec)
    if kind == "mock":
        return MockModel(name, spec)
    raise ValueError(f"model {name!r}: unknown type {kind!r} (supported: hf, mock)")


# ----------------------------------------------------------------------------- environment info


def library_versions() -> dict[str, str]:
    out = {"python": platform.python_version()}
    for mod in ("torch", "transformers", "peft", "sacrebleu", "numpy", "huggingface_hub"):
        try:
            out[mod] = __import__(mod).__version__
        except Exception:  # noqa: BLE001
            out[mod] = "not installed"
    return out


def file_fingerprint(path: Path, max_bytes: int = 64 << 20) -> str:
    """sha256 of a file (first `max_bytes` only for very large files, flagged in the string)."""
    h = hashlib.sha256()
    size = path.stat().st_size
    with open(path, "rb") as f:
        h.update(f.read(max_bytes))
    return h.hexdigest() + ("" if size <= max_bytes else f"+first{max_bytes}B_of_{size}B")


# ----------------------------------------------------------------------------- Hugging Face


class HFModel:
    """Transformers causal LM, optionally with a PEFT/LoRA adapter on top.

    chat: "auto" uses the tokenizer's chat template when it has one, true/false force it.
    Left padding is used everywhere so the last positions of a batch line up; scoring then needs
    logits only for those positions (`logits_to_keep`), which matters for 250k-token vocabularies.
    """

    synthetic = False

    def __init__(self, name: str, spec: dict[str, Any]) -> None:
        import torch
        import transformers

        self.id = name
        self.spec = spec
        self.torch = torch
        source = os.path.expandvars(os.path.expanduser(spec["model"]))
        revision = spec.get("revision")
        if not Path(source).exists():  # hub model: the lock file decides the commit
            revision = locked_revision(source, revision)
            self.spec = {**spec, "revision": revision}
        self.trust = bool(spec.get("trust_remote_code", False))
        dtype = getattr(torch, spec.get("dtype", "bfloat16"))
        self.batch_size = int(spec.get("batch_size", 16))
        self.max_length = int(spec.get("max_length", 8192))

        # The tokenizer/chat template saved next to an adapter is what it was trained with.
        adapter_dir = Path(os.path.expandvars(os.path.expanduser(spec["adapter"]))) if spec.get("adapter") else None
        if spec.get("tokenizer"):
            # Override, e.g. to give an untuned model the chat template its SFT'd version uses.
            tok_source, tok_rev = os.path.expandvars(os.path.expanduser(spec["tokenizer"])), None
        elif adapter_dir and (adapter_dir / "tokenizer.json").exists():
            tok_source, tok_rev = str(adapter_dir), None
        else:
            tok_source, tok_rev = source, revision
        self.tokenizer = transformers.AutoTokenizer.from_pretrained(
            tok_source, revision=tok_rev, trust_remote_code=self.trust)
        self.tokenizer_source = tok_source
        self.tokenizer.padding_side = "left"
        if self.tokenizer.pad_token_id is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token

        self.model = self._load_base(source, revision, dtype)
        self.adapter_info: dict[str, Any] | None = None
        if adapter_dir:
            self.model, self.adapter_info = self._load_adapter(
                self.model, adapter_dir, bool(spec.get("merge_adapter", False))
            )
        self.model.eval()
        self.device = next(self.model.parameters()).device

        chat = spec.get("chat", "auto")
        has_template = bool(getattr(self.tokenizer, "chat_template", None))
        if chat == "auto":
            chat = has_template
        if chat and not has_template:
            raise ValueError(f"model {name!r}: chat=true but the tokenizer has no chat template")
        self.chat = bool(chat)
        self.system_prompt = spec.get("system_prompt")
        self.chat_kwargs = spec.get("chat_template_kwargs") or {}
        self.eos_ids = self._eos_ids()

    # -- loading
    def _load_base(self, source: str, revision: str | None, dtype: Any) -> Any:
        import transformers

        kwargs: dict[str, Any] = {"revision": revision, "dtype": dtype,
                                  "trust_remote_code": self.trust}
        if self.torch.cuda.is_available():
            kwargs["device_map"] = {"": 0}
        try:
            return transformers.AutoModelForCausalLM.from_pretrained(source, **kwargs)
        except (ValueError, KeyError):
            # Some multimodal checkpoints are not registered for AutoModelForCausalLM: fall back
            # to the class named in the config.
            cfg = transformers.AutoConfig.from_pretrained(
                source, revision=revision, trust_remote_code=self.trust)
            cls = getattr(transformers, (cfg.architectures or [""])[0], None)
            if cls is None:
                raise
            return cls.from_pretrained(source, **kwargs)

    def _load_adapter(self, model: Any, adapter_dir: Path, merge: bool) -> tuple[Any, dict]:
        from peft import PeftModel
        from safetensors.torch import load_file

        model = PeftModel.from_pretrained(model, str(adapter_dir))
        # PEFT only warns when adapter keys don't match module names, which would silently
        # evaluate the base model. Check every tensor in the file landed in the model.
        saved = load_file(str(adapter_dir / "adapter_model.safetensors"))
        loaded = {
            n.replace(".default.", "."): p for n, p in model.named_parameters() if "lora_" in n
        }
        missing = sorted(set(saved) - set(loaded))
        if missing or not loaded:
            raise RuntimeError(
                f"adapter {adapter_dir} did not load: {len(missing)} tensors have no module "
                f"in the model (e.g. {missing[:2]})"
            )
        for n, t in saved.items():
            if not self.torch.equal(loaded[n].detach().cpu().to(t.dtype), t):
                raise RuntimeError(f"adapter tensor {n} differs from the file after loading")
        info = {
            "path": str(adapter_dir),
            "n_tensors_verified": len(saved),
            "sha256": file_fingerprint(adapter_dir / "adapter_model.safetensors"),
            "merged": merge,
        }
        if merge:
            model = model.merge_and_unload()
        return model, info

    # -- prompt formatting
    def _render(self, prompt: str) -> str:
        if not self.chat:
            return prompt
        messages = ([{"role": "system", "content": self.system_prompt}] if self.system_prompt else [])
        messages.append({"role": "user", "content": prompt})
        return self.tokenizer.apply_chat_template(
            messages, add_generation_prompt=True, tokenize=False, **self.chat_kwargs
        )

    def _encode(self, rendered: str) -> list[int]:
        # chat templates already contain BOS; raw prompts need it added
        return self.tokenizer(rendered, add_special_tokens=not self.chat)["input_ids"]

    def _fit(self, ids: list[int]) -> tuple[list[int], list[str]]:
        """Keep the last max_length tokens (the question and answer cue) and say so loudly: a cut
        removes the start of the prompt, i.e. the instruction and the earliest few-shot examples."""
        if len(ids) <= self.max_length:
            return ids, []
        return ids[-self.max_length:], [
            f"prompt was {len(ids)} tokens, cut to the last {self.max_length} (max_length): "
            "instruction/early shots removed"]

    def _batches(self, order: list[int], lengths: list[int]):
        order = sorted(order, key=lambda i: -lengths[i])  # longest first: OOM shows up early
        for s in range(0, len(order), self.batch_size):
            yield order[s : s + self.batch_size]

    def _pad(self, seqs: list[list[int]]):
        torch = self.torch
        width = max(len(s) for s in seqs)
        pad = self.tokenizer.pad_token_id
        ids = torch.tensor([[pad] * (width - len(s)) + s for s in seqs], device=self.device)
        mask = torch.tensor([[0] * (width - len(s)) + [1] * len(s) for s in seqs], device=self.device)
        return ids, mask

    @staticmethod
    def _positions(mask: Any) -> Any:
        """Position ids that start at 0 on the first real token. A plain forward() would number
        left-padding too, so the same prompt scored in a batch and alone gave different
        log-probs (up to ~0.6 nats observed in bf16); generate() does this internally."""
        return (mask.cumsum(-1) - 1).clamp(min=0)

    def _with_oom_retry(self, fn, items: list[int]):
        try:
            return fn(items)
        except self.torch.cuda.OutOfMemoryError:
            if len(items) == 1:
                raise
            self.torch.cuda.empty_cache()
            mid = len(items) // 2
            return self._with_oom_retry(fn, items[:mid]) + self._with_oom_retry(fn, items[mid:])

    # Chat turn-end markers. A base model's tokenizer/generation_config EOS is <|endoftext|>, but SFT on the chat
    # template teaches it to end a turn with <|im_end|>; without stopping there the output runs on into a fake
    # "assistant" turn and gets scored whole (found 2026-12-09: FLORES x2en 19.5 vs 40.9 once cut).
    _TURN_END_TOKENS = ("<|im_end|>", "<end_of_turn>", "<turn|>", "<|eot_id|>")

    def _eos_ids(self) -> set[int]:
        eos = {self.tokenizer.eos_token_id}
        gen = self.model.generation_config.eos_token_id
        eos |= set(gen if isinstance(gen, list) else [gen])
        if self.chat:
            vocab = self.tokenizer.get_vocab()
            eos |= {vocab[t] for t in self._TURN_END_TOKENS if t in vocab}
        eos.discard(None)
        return eos

    # -- generation
    def generate(self, prompts, max_new_tokens, stop=()):
        rendered = [self._render(p) for p in prompts]
        fitted = [self._fit(self._encode(r)) for r in rendered]
        enc = [f[0] for f in fitted]
        results: list[Generation | None] = [None] * len(prompts)

        def run(idx: list[int]) -> list[tuple[int, Generation]]:
            ids, mask = self._pad([enc[i] for i in idx])
            with self.torch.inference_mode():
                out = self.model.generate(
                    input_ids=ids, attention_mask=mask, max_new_tokens=max_new_tokens,
                    do_sample=False, temperature=None, top_p=None, top_k=None,
                    pad_token_id=self.tokenizer.pad_token_id, eos_token_id=sorted(self.eos_ids),
                )
            res = []
            for row, i in zip(out[:, ids.shape[1]:], idx, strict=True):
                toks = row.tolist()
                cut = next((k + 1 for k, t in enumerate(toks) if t in self.eos_ids), None)
                finished = cut is not None
                toks = toks[:cut] if finished else toks    # drop padding after the end token
                text = self.tokenizer.decode(toks, skip_special_tokens=True)
                for s in stop:
                    if s and s in text:
                        text, finished = text[: text.index(s)], True
                res.append((i, Generation(text, rendered[i], len(toks), not finished, fitted[i][1])))
            return res

        for batch in self._batches(list(range(len(prompts))), [len(e) for e in enc]):
            for i, g in self._with_oom_retry(run, batch):
                results[i] = g
        return results  # type: ignore[return-value]

    # -- scoring
    def score_choices(self, prompts, choices):
        torch = self.torch
        rendered = [self._render(p) for p in prompts]
        results: list[Scored | None] = [None] * len(prompts)
        sep = "" if self.chat else " "   # raw prompts end in "Answer:"; chat turns start fresh
        cont = [[self.tokenizer(sep + c, add_special_tokens=False)["input_ids"] for c in cs]
                for cs in choices]
        fitted = [self._fit(self._encode(r)) for r in rendered]
        ctx = [f[0] for f in fitted]

        # Fast path: every choice is one token, so a single forward pass per prompt suffices.
        single = [i for i in range(len(prompts)) if all(len(c) == 1 for c in cont[i])]
        multi = [i for i in range(len(prompts)) if i not in set(single)]

        def run_single(idx: list[int]):
            ids, mask = self._pad([ctx[i] for i in idx])
            with torch.inference_mode():
                logits = self.model(input_ids=ids, attention_mask=mask, position_ids=self._positions(mask),
                                    logits_to_keep=1).logits
            lp = torch.log_softmax(logits[:, -1, :].float(), dim=-1)
            return [
                (i, [lp[r, c[0]].item() for c in cont[i]]) for r, i in enumerate(idx)
            ]

        for batch in self._batches(single, [len(c) for c in ctx]):
            for i, lps in self._with_oom_retry(run_single, batch):
                results[i] = Scored(lps, rendered[i], fitted[i][1])

        # General path: score each (context + choice) sequence, summing continuation log-probs.
        pairs = [(i, j) for i in multi for j in range(len(cont[i]))]
        seqs = {(i, j): ctx[i] + cont[i][j] for i, j in pairs}
        keys = list(range(len(pairs)))

        def run_multi(idx: list[int]):
            batch = [seqs[pairs[k]] for k in idx]
            conts = [cont[pairs[k][0]][pairs[k][1]] for k in idx]
            ids, mask = self._pad(batch)
            keep = max(len(c) for c in conts) + 1
            with torch.inference_mode():
                logits = self.model(input_ids=ids, attention_mask=mask, position_ids=self._positions(mask),
                                    logits_to_keep=keep).logits
            lp = torch.log_softmax(logits.float(), dim=-1)  # [B, keep, V]
            out = []
            for r, (k, c) in enumerate(zip(idx, conts, strict=True)):
                # position t of the kept window predicts token t+1; continuation occupies the
                # last len(c) tokens of the sequence
                pos = range(keep - 1 - len(c), keep - 1)
                out.append((k, sum(lp[r, p, t].item() for p, t in zip(pos, c, strict=True))))
            return out

        scores: dict[int, float] = {}
        lens = [len(seqs[p]) for p in pairs]
        for batch in self._batches(keys, lens):
            for k, s in self._with_oom_retry(run_multi, batch):
                scores[k] = s
        by_prompt: dict[int, list[float]] = {i: [0.0] * len(cont[i]) for i in multi}
        for k, (i, j) in enumerate(pairs):
            by_prompt[i][j] = scores[k]
        for i in multi:
            results[i] = Scored(by_prompt[i], rendered[i], fitted[i][1])
        return results  # type: ignore[return-value]

    # -- metadata
    def metadata(self) -> dict[str, Any]:
        meta: dict[str, Any] = {
            "id": self.id,
            "type": "hf",
            "model": self.spec["model"],
            "tokenizer_source": self.tokenizer_source,
            "revision_requested": self.spec.get("revision"),
            "revision_resolved": self._resolved_revision(),
            "adapter": self.adapter_info,
            "dtype": self.spec.get("dtype", "bfloat16"),
            "prompt_mode": "chat_template" if self.chat else "raw_completion",
            "system_prompt": self.system_prompt,
            "chat_template_kwargs": self.chat_kwargs,
            "chat_template_sha256": hashlib.sha256(
                (getattr(self.tokenizer, "chat_template", "") or "").encode()
            ).hexdigest()[:16],
            "tokenizer_vocab_size": len(self.tokenizer),
            "batch_size": self.batch_size,
            "max_length": self.max_length,
            "deviations": self.spec.get("deviations"),
            "training": self.spec.get("training"),
            "libraries": library_versions(),
        }
        try:
            meta["gpus"] = [self.torch.cuda.get_device_name(i)
                            for i in range(self.torch.cuda.device_count())]
        except Exception:  # noqa: BLE001
            meta["gpus"] = []
        return meta

    def _resolved_revision(self) -> str | None:
        """Commit of the base model: the pinned SHA itself, or the hub's answer for a branch or
        tag; for a local directory, its path plus a hash of config.json. None = could not tell
        (offline and not pinned), which the run record then shows."""
        src = os.path.expandvars(os.path.expanduser(self.spec["model"]))
        if Path(src).exists():
            cfg = Path(src) / "config.json"
            return f"local:{src}" + (f" config_sha256={file_fingerprint(cfg)[:16]}" if cfg.exists() else "")
        rev = self.spec.get("revision")
        if rev and re.fullmatch(r"[0-9a-f]{40}", rev):
            return rev
        try:
            from huggingface_hub import HfApi

            return HfApi().model_info(src, revision=rev).sha
        except Exception:  # noqa: BLE001
            return None


# ----------------------------------------------------------------------------- mock


class MockModel:
    """Plumbing-only model: seeded pseudo-random choice scores and a canned generation.

    It exists so the whole pipeline (runner, sample reports, inspect, compare) can be exercised
    without a GPU. Its scores mean nothing; everything it writes is flagged `synthetic`.
    """

    synthetic = True

    def __init__(self, name: str, spec: dict[str, Any]) -> None:
        self.id = name
        self.seed = int(spec.get("seed", 0))
        self.skill = float(spec.get("skill", 0.0))  # >0 lets tests bias it toward choice 0

    def _rng(self, text: str) -> random.Random:
        return random.Random(hashlib.sha256(f"{self.seed}|{text}".encode()).hexdigest())

    def generate(self, prompts, max_new_tokens, stop=()):
        return [Generation(f"[mock output {self._rng(p).randint(0, 99)}]", p, 4) for p in prompts]

    def score_choices(self, prompts, choices):
        out = []
        for p, cs in zip(prompts, choices, strict=True):
            rng = self._rng(p)
            lps = [-rng.random() * 3 for _ in cs]
            lps[0] += self.skill
            out.append(Scored(lps, p))
        return out

    def metadata(self) -> dict[str, Any]:
        return {"id": self.id, "type": "mock", "synthetic": True, "seed": self.seed,
                "prompt_mode": "raw_completion", "libraries": library_versions()}
