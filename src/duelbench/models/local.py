"""Models that run in this Python process with PyTorch, on CUDA, Apple MPS or CPU.

* timm image classifiers               (timm:resnet50.a1_in1k)
* zero-shot CLIP / SigLIP classifiers  (clip:openai/clip-vit-base-patch32)
* transformers chat models             (hf:Qwen/Qwen3-0.6B)
* sentence-transformers embeddings     (st:sentence-transformers/all-MiniLM-L6-v2)

Requests are grouped into batches automatically (micro-batching), and each batch
runs on one worker thread so the event loop stays free and the device is used by
one batch at a time.
"""

from __future__ import annotations

import asyncio
import time
from concurrent.futures import ThreadPoolExecutor
from typing import Any

from ..types import (
    ClassifyRequest,
    ClassifyResult,
    EmbedRequest,
    EmbedResult,
    GenerateRequest,
    GenerateResult,
    Image,
    Usage,
)
from .base import LOCAL_MACHINE, CapabilityError, Model, ModelError


def _require(module: str, extra: str):
    try:
        return __import__(module)
    except ImportError as e:
        raise ModelError(f"this backend needs `{module}`: pip install 'duelbench[{extra}]'", fatal=True) from e


class Batcher:
    """Collect concurrent requests into batches for a blocking function."""

    def __init__(self, fn, max_batch: int = 32, max_wait: float = 0.02):
        self.fn = fn
        self.max_batch = max(1, int(max_batch))
        self.max_wait = max_wait
        self.pending: list = []
        self.timer = None
        self.executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="duelbench-model")

    async def submit(self, item: Any) -> Any:
        loop = asyncio.get_running_loop()
        fut = loop.create_future()
        self.pending.append((item, fut))
        if len(self.pending) >= self.max_batch:
            self._flush(loop)
        elif self.timer is None:
            self.timer = loop.call_later(self.max_wait, self._flush, loop)
        return await fut

    def _flush(self, loop) -> None:
        if self.timer is not None:
            self.timer.cancel()
            self.timer = None
        batch, self.pending = self.pending[: self.max_batch], self.pending[self.max_batch :]
        if self.pending:
            self.timer = loop.call_later(self.max_wait, self._flush, loop)
        if not batch:
            return
        items = [b[0] for b in batch]
        cf = loop.run_in_executor(self.executor, self.fn, items)

        def done(f):
            try:
                results = f.result()
            except BaseException as e:  # noqa: BLE001 - propagate to every waiter
                for _, fut in batch:
                    if not fut.done():
                        fut.set_exception(e)
                return
            for (_, fut), r in zip(batch, results, strict=True):
                if not fut.done():
                    fut.set_result(r)

        cf.add_done_callback(done)

    async def run(self, fn, *args):
        """Run a one-off blocking call on the model thread (loading weights, ...)."""
        return await asyncio.get_running_loop().run_in_executor(self.executor, fn, *args)

    def close(self) -> None:
        self.executor.shutdown(wait=False, cancel_futures=True)


class TorchModel(Model):
    """Common plumbing: device choice, worker thread, load timing."""

    default_concurrency = 64  # plenty of requests in flight so batches fill up

    def __init__(self, name: str, **kw: Any):
        super().__init__(name, **kw)
        self.device = "unloaded"
        self.batch_size = int(self.options.get("batch_size", 32))
        self.batcher = Batcher(self._run_batch, self.batch_size)
        self.load_s: float | None = None
        self.n_params: int | None = None
        self._started = False
        self._start_lock = asyncio.Lock()

    def resource(self) -> str | None:
        return LOCAL_MACHINE  # local models share the accelerator and the memory

    async def start(self) -> None:
        async with self._start_lock:
            if self._started:
                return
            t0 = time.perf_counter()
            await self.batcher.run(self._load)
            self.load_s = time.perf_counter() - t0
            self._started = True

    def _load(self) -> None:  # runs on the model thread
        raise NotImplementedError

    def _run_batch(self, items: list) -> list:  # runs on the model thread
        raise NotImplementedError

    def describe(self) -> dict:
        from ..device import device_name

        d = super().describe() | {"device": self.device, "batch_size": self.batch_size}
        if self.device != "unloaded":
            d["device_name"] = device_name(self.device)
        if self.load_s is not None:
            d["load_s"] = round(self.load_s, 2)
        if self.n_params:
            d["params_m"] = round(self.n_params / 1e6, 1)
        return d

    async def close(self) -> None:
        self.batcher.close()


# --------------------------------------------------------------------- timm


class Timm(TorchModel):
    backend = "timm"

    def __init__(self, name: str, **kw: Any):
        super().__init__(name, **kw)
        self.capabilities = {"classify"}
        self.class_ids: list[str] | None = None  # WordNet id of each output of the model
        self._map_cache: dict = {}

    def _load(self) -> None:
        torch = _require("torch", "vision")
        timm = _require("timm", "vision")
        from ..device import torch_device

        self.device = torch_device(self.options.get("device", "auto"))
        torch.set_grad_enabled(False)
        m = timm.create_model(self.name, pretrained=True)
        m.eval().to(self.device)
        dtype = {"fp16": torch.float16, "float16": torch.float16, "bf16": torch.bfloat16,
                 "bfloat16": torch.bfloat16}.get(str(self.options.get("dtype", "")).lower())
        if dtype is not None:
            m = m.to(dtype)
        self.model = m
        cfg = timm.data.resolve_data_config({}, model=m)
        self.transform = timm.data.create_transform(**cfg)
        self.n_params = sum(p.numel() for p in m.parameters())
        try:
            from timm.data import ImageNetInfo, infer_imagenet_subset

            subset = infer_imagenet_subset(m)
            if subset:
                self.class_ids = list(ImageNetInfo(subset).label_names())
        except Exception:  # noqa: BLE001 - not an ImageNet model
            self.class_ids = None

    def _mapping(self, req: ClassifyRequest) -> list[int]:
        key = tuple(req.label_ids or req.labels)
        if key in self._map_cache:
            return self._map_cache[key]
        n_out = self.model.num_classes if hasattr(self.model, "num_classes") else None
        if req.label_ids and self.class_ids:
            pos = {wnid: i for i, wnid in enumerate(self.class_ids)}
            mapping = [pos.get(w, -1) for w in req.label_ids]
        elif n_out == len(req.labels):
            mapping = list(range(len(req.labels)))  # same label space, same order
        else:
            raise CapabilityError(f"{self.label}: cannot map the task's labels to this model's "
                                  f"{n_out} classes (give label_ids, or use a zero-shot clip: model)")
        if all(i < 0 for i in mapping):
            raise CapabilityError(f"{self.label}: none of the task's classes exist in this model")
        self._map_cache[key] = mapping
        return mapping

    def _run_batch(self, items: list[ClassifyRequest]) -> list[ClassifyResult]:
        torch = __import__("torch")
        t0 = time.perf_counter()
        x = torch.stack([self.transform(r.input.pil()) for r in items]).to(self.device)
        if next(self.model.parameters()).dtype != torch.float32:
            x = x.to(next(self.model.parameters()).dtype)
        t1 = time.perf_counter()
        logits = self.model(x).float()
        if self.device.startswith("cuda"):
            torch.cuda.synchronize()
        elif self.device == "mps":
            torch.mps.synchronize()
        t2 = time.perf_counter()
        probs = logits.softmax(-1).cpu()
        out = []
        per_item = (t2 - t0) / len(items)
        for r, p in zip(items, probs, strict=True):
            mapping = self._mapping(r)
            idx = torch.tensor([max(i, 0) for i in mapping])
            scores = p[idx].clone()
            scores[torch.tensor([i < 0 for i in mapping])] = -1.0
            k = min(max(r.k, 1), len(mapping))
            top = scores.topk(k)
            out.append(ClassifyResult(ranking=top.indices.tolist(), scores=[round(v, 6) for v in top.values.tolist()],
                                      latency_s=per_item))
        self.last_batch = {"preprocess_s": t1 - t0, "forward_s": t2 - t1, "n": len(items)}
        return out

    async def classify(self, req: ClassifyRequest) -> ClassifyResult:
        if not isinstance(req.input, Image):
            raise CapabilityError(f"{self.label} classifies images only")
        await self.start()
        return await self.batcher.submit(req)


# --------------------------------------------------------------------- CLIP / SigLIP zero-shot


def pooled(out):
    """The feature tensor of get_text_features / get_image_features: transformers 4 returns the tensor itself,
    transformers 5 an output object that holds it in `pooler_output`."""
    return getattr(out, "pooler_output", out)


class Clip(TorchModel):
    """Zero-shot image classification: compare the image with 'a photo of a {label}.'"""

    backend = "clip"

    def __init__(self, name: str, **kw: Any):
        super().__init__(name, **kw)
        self.capabilities = {"classify"}
        tpl = self.options.get("templates") or "a photo of a {}."
        self.templates = [t for t in str(tpl).split("|") if t]
        self._text_cache: dict = {}

    def _load(self) -> None:
        torch = _require("torch", "vision")
        transformers = _require("transformers", "vision")
        from ..device import torch_device

        self.device = torch_device(self.options.get("device", "auto"))
        torch.set_grad_enabled(False)
        self.model = transformers.AutoModel.from_pretrained(self.name).eval().to(self.device)
        self.processor = transformers.AutoProcessor.from_pretrained(self.name)
        self.is_siglip = "siglip" in type(self.model).__name__.lower()
        self.n_params = sum(p.numel() for p in self.model.parameters())

    def _text_features(self, labels: tuple[str, ...]):
        torch = __import__("torch")
        if labels in self._text_cache:
            return self._text_cache[labels]
        feats = []
        for lab in labels:
            name = lab.split(",")[0].strip()
            texts = [t.format(name) for t in self.templates]
            kw = {"padding": "max_length", "max_length": 64} if self.is_siglip else {"padding": True}
            tok = self.processor(text=texts, return_tensors="pt", truncation=True, **kw).to(self.device)
            f = pooled(self.model.get_text_features(**tok))
            f = f / f.norm(dim=-1, keepdim=True)
            f = f.mean(0)
            feats.append(f / f.norm())
        out = torch.stack(feats)
        self._text_cache[labels] = out
        return out

    def _run_batch(self, items: list[ClassifyRequest]) -> list[ClassifyResult]:
        t0 = time.perf_counter()
        pix = self.processor(images=[r.input.pil() for r in items], return_tensors="pt").to(self.device)
        img = pooled(self.model.get_image_features(**pix))
        img = img / img.norm(dim=-1, keepdim=True)
        out = []
        sims_all = {}
        for i, r in enumerate(items):
            key = tuple(r.labels)
            if key not in sims_all:
                sims_all[key] = self._text_features(key)
            sims = (img[i] @ sims_all[key].T).float().cpu()
            k = min(max(r.k, 1), len(r.labels))
            top = sims.topk(k)
            out.append(ClassifyResult(ranking=top.indices.tolist(),
                                      scores=[round(v, 6) for v in top.values.tolist()]))
        per = (time.perf_counter() - t0) / len(items)
        for o in out:
            o.latency_s = per
        return out

    async def classify(self, req: ClassifyRequest) -> ClassifyResult:
        if not isinstance(req.input, Image):
            raise CapabilityError(f"{self.label} classifies images only")
        await self.start()
        return await self.batcher.submit(req)


# --------------------------------------------------------------------- transformers text generation


class HFText(TorchModel):
    """A chat model run with transformers. One request at a time (no batching)."""

    backend = "hf"
    default_concurrency = 1

    def __init__(self, name: str, **kw: Any):
        super().__init__(name, **kw)
        self.capabilities = {"generate"}
        self.batcher.max_batch = 1

    def _load(self) -> None:
        torch = _require("torch", "transformers")
        transformers = _require("transformers", "transformers")
        from ..device import torch_device, torch_dtype

        self.device = torch_device(self.options.get("device", "auto"))
        dtype = torch_dtype(self.device, self.options.get("dtype", "auto"))
        torch.set_grad_enabled(False)
        trust = str(self.options.get("trust_remote_code", "false")).lower() == "true"
        self.tokenizer = transformers.AutoTokenizer.from_pretrained(self.name, trust_remote_code=trust)
        self.model = transformers.AutoModelForCausalLM.from_pretrained(
            self.name, torch_dtype=dtype, trust_remote_code=trust).eval().to(self.device)
        self.n_params = sum(p.numel() for p in self.model.parameters())

    def _run_batch(self, items: list[GenerateRequest]) -> list[GenerateResult]:
        torch = __import__("torch")
        req = items[0]
        msgs = [{"role": m.role if m.role != "tool" else "user", "content": m.text()} for m in req.messages]
        kwargs = {}
        if "enable_thinking" in self.options:
            kwargs["enable_thinking"] = str(self.options["enable_thinking"]).lower() == "true"
        ids = self.tokenizer.apply_chat_template(msgs, add_generation_prompt=True, return_tensors="pt",
                                                 **kwargs).to(self.device)
        gen: dict[str, Any] = {"max_new_tokens": req.max_tokens or 1024}
        if req.temperature and req.temperature > 0:
            gen.update(do_sample=True, temperature=req.temperature, top_p=req.top_p or 1.0)
            if req.seed is not None:
                torch.manual_seed(req.seed)
        else:
            gen.update(do_sample=False)
        t0 = time.perf_counter()
        out = self.model.generate(ids, attention_mask=torch.ones_like(ids),
                                  pad_token_id=self.tokenizer.eos_token_id, **gen)
        latency = time.perf_counter() - t0
        new = out[0, ids.shape[1]:]
        text = self.tokenizer.decode(new, skip_special_tokens=True)
        reason = "length" if new.shape[0] >= gen["max_new_tokens"] else "stop"
        for s in req.stop or []:
            if s in text:
                text, reason = text.split(s, 1)[0], "stop"
        return [GenerateResult(text=text, stop_reason=reason, usage=Usage(int(ids.shape[1]), int(new.shape[0])),
                               latency_s=latency, extra={"decode_tok_s": new.shape[0] / max(latency, 1e-9)})]

    async def generate(self, req: GenerateRequest) -> GenerateResult:
        if req.tools:
            raise CapabilityError(f"{self.label} has no native tool calling")
        await self.start()
        return await self.batcher.submit(self.merged(req))


# --------------------------------------------------------------------- sentence-transformers


class SentenceTransformer(TorchModel):
    backend = "st"

    def __init__(self, name: str, **kw: Any):
        super().__init__(name, **kw)
        self.capabilities = {"embed"}
        self.batcher.max_batch = 1  # each request is already a list of texts

    def _load(self) -> None:
        _require("torch", "embeddings")
        st = _require("sentence_transformers", "embeddings")
        from ..device import torch_device

        self.device = torch_device(self.options.get("device", "auto"))
        trust = str(self.options.get("trust_remote_code", "false")).lower() == "true"
        self.model = st.SentenceTransformer(self.name, device=self.device, trust_remote_code=trust)
        self.n_params = sum(p.numel() for p in self.model.parameters())

    def _run_batch(self, items: list[EmbedRequest]) -> list[EmbedResult]:
        req = items[0]
        prefix = self.options.get(f"{req.purpose}_prefix", self.options.get("prefix", "")) if req.purpose else \
            self.options.get("prefix", "")
        t0 = time.perf_counter()
        vecs = self.model.encode([prefix + t for t in req.texts], batch_size=self.batch_size,
                                 normalize_embeddings=True, convert_to_numpy=True)
        return [EmbedResult(vectors=vecs.tolist(), latency_s=time.perf_counter() - t0)]

    async def embed(self, req: EmbedRequest) -> EmbedResult:
        await self.start()
        return await self.batcher.submit(req)
