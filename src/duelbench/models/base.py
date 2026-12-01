"""Model adapters: one small class per kind of backend.

A model declares its capabilities ("generate", "vision", "tools", "classify",
"embed", "predict"). The engine asks for what a task needs; when a capability is
missing but can be emulated (a chat model classifying an image by picking a
letter), the base class does it.
"""

from __future__ import annotations

import difflib
import re
import time
from typing import Any, ClassVar

from ..types import (
    ClassifyRequest,
    ClassifyResult,
    EmbedRequest,
    EmbedResult,
    GenerateRequest,
    GenerateResult,
    Image,
    Message,
    PredictRequest,
    PredictResult,
)
from ..util import LETTERS, strip_thinking

LOCAL_MACHINE = "this-machine"

# Bump when the prompt or the answer matching of `generative_classify` changes (it is part of the cache key).
GENERATIVE_CLASSIFY_VERSION = 3


class ModelError(RuntimeError):
    """A failed call. `retryable` errors (rate limits, timeouts, 5xx) are retried."""

    def __init__(self, message: str, retryable: bool = False, fatal: bool = False):
        super().__init__(message)
        self.retryable = retryable
        self.fatal = fatal  # e.g. bad API key: stop calling this model at all


class CapabilityError(ModelError):
    def __init__(self, message: str):
        super().__init__(message, retryable=False, fatal=True)


class Model:
    backend: ClassVar[str] = "base"
    default_concurrency: ClassVar[int] = 4

    def __init__(self, name: str, *, label: str | None = None, params: dict | None = None,
                 concurrency: int | None = None, timeout: float | None = None, **options: Any):
        self.name = name
        self.label = label or f"{self.backend}:{name}"
        self.params = dict(params or {})  # generation defaults (temperature, max_tokens, ...)
        self.options = options  # backend options (base_url, device, think, ...)
        self.concurrency = int(concurrency or self.default_concurrency)
        self.timeout = float(timeout or options.pop("request_timeout", 600))
        self.capabilities: set[str] = set()

    # -- capabilities ---------------------------------------------------------------

    async def generate(self, req: GenerateRequest) -> GenerateResult:
        raise CapabilityError(f"{self.label} cannot generate text")

    async def classify(self, req: ClassifyRequest) -> ClassifyResult:
        if "generate" in self.capabilities:
            return await generative_classify(self, req)
        raise CapabilityError(f"{self.label} cannot classify")

    def cache_kind(self, kind: str) -> str:
        """The call kind as it enters the cache key. A chat model classifying through `generative_classify` caches
        the final ranking, which depends on duelbench's prompt and matching: their version is part of the key,
        so changing them does not silently reuse rankings made the old way."""
        if kind == "classify" and type(self).classify is Model.classify and "generate" in self.capabilities:
            return f"classify/generative-v{GENERATIVE_CLASSIFY_VERSION}"
        return kind

    async def embed(self, req: EmbedRequest) -> EmbedResult:
        raise CapabilityError(f"{self.label} cannot embed text")

    async def predict(self, req: PredictRequest) -> PredictResult:
        raise CapabilityError(f"{self.label} has no generic predict()")

    # -- lifecycle and description ----------------------------------------------------

    async def start(self) -> None:
        """Load weights, check the server... Called once before the first request."""

    async def close(self) -> None:
        pass

    def resource(self) -> str | None:
        """Contestants sharing a resource run one after the other. Everything computed on this
        machine shares it, so that timings and memory are not disturbed by another contestant;
        remote APIs (None) run concurrently."""
        return None

    def fingerprint(self) -> dict:
        """What identifies this model's outputs in the cache."""
        relevant = {k: v for k, v in self.options.items() if k not in _NOT_FINGERPRINTED}
        return {"backend": self.backend, "name": self.name, "params": self.params, "options": relevant}

    def describe(self) -> dict:
        return {"label": self.label, "backend": self.backend, "name": self.name,
                "capabilities": sorted(self.capabilities), "params": self.params}

    def merged(self, req: GenerateRequest) -> GenerateRequest:
        """Apply this contestant's own generation settings over the task defaults."""
        p = self.params
        if not p:
            return req
        extra = dict(req.extra)
        extra.update(p.get("extra", {}))
        return GenerateRequest(
            messages=req.messages,
            max_tokens=p.get("max_tokens", req.max_tokens),
            temperature=p.get("temperature", req.temperature),
            top_p=p.get("top_p", req.top_p),
            stop=p.get("stop", req.stop),
            seed=p.get("seed", req.seed),
            tools=req.tools,
            extra=extra,
        )


# Options that only affect where/how fast a model runs, not what it answers.
_NOT_FINGERPRINTED = {"api_key", "api_key_env", "concurrency", "request_timeout", "device", "batch_size",
                      "host", "keep_alive", "num_thread", "local"}


# --------------------------------------------------------------------- generative classification


def _norm(s: str) -> str:
    return re.sub(r"[^a-z0-9 ]+", " ", s.lower()).strip()


async def generative_classify(model: Model, req: ClassifyRequest) -> ClassifyResult:
    """Classify with a chat model: pick a letter when there are few labels, otherwise
    answer freely and map the answer to the closest label names."""
    parts: list = []
    if isinstance(req.input, Image):
        if "vision" not in model.capabilities:
            raise CapabilityError(f"{model.label} cannot see images")
        parts.append(req.input)
        what = "this image"
    else:
        parts.append(str(req.input))
        what = "this text"
    t0 = time.perf_counter()
    if len(req.labels) <= len(LETTERS):
        options = "\n".join(f"{LETTERS[i]}. {lab}" for i, lab in enumerate(req.labels))
        instr = req.instruction or f"Which category best describes {what}?"
        parts.append(f"{instr}\n\n{options}\n\nAnswer with the letter of the correct option only.")
        res = await model.generate(GenerateRequest(messages=[Message("user", parts)], max_tokens=1024,
                                                   temperature=0.0))
        text = strip_thinking(res.text)
        letter = extract_letter(text, len(req.labels))
        if letter is None:
            # fall back to matching the label text itself
            ranking = _rank_by_text(text, req.labels)
        else:
            first = LETTERS.index(letter)
            ranking = [first] + [i for i in range(len(req.labels)) if i != first]
    else:
        # Too many labels to list: the model names the object, and the name is matched to the labels. Asking for
        # the most specific name matters: a generic "fish" or "dog" cannot match any fine-grained label.
        instr = req.instruction or (f"What is the main object or category shown in {what}? Name it as precisely "
                                    "as you can: the species, breed, model or exact kind of object (for example "
                                    "'golden retriever' rather than 'dog').")
        parts.append(f"{instr} Answer with a short noun phrase only.")
        res = await model.generate(GenerateRequest(messages=[Message("user", parts)], max_tokens=1024,
                                                   temperature=0.0))
        text = strip_thinking(res.text)
        ranking = _rank_by_text(text, req.labels)
    return ClassifyResult(ranking=ranking[: max(req.k, 1)], raw=text, usage=res.usage,
                          latency_s=res.latency_s or (time.perf_counter() - t0))


# Words that say nothing about the object ("a photo of the ...").
_FILLER = {"a", "an", "the", "of", "this", "that", "is", "it", "its", "image", "photo", "picture", "shows",
           "showing", "shown", "depicts", "main", "object", "in", "on", "with", "and", "some", "there"}


def _singular(w: str) -> str:
    if len(w) > 4 and w.endswith("ies"):
        return w[:-3] + "y"
    if len(w) > 4 and w.endswith(("ches", "shes", "sses", "xes")):
        return w[:-2]
    if len(w) > 3 and w.endswith("s") and not w.endswith(("ss", "us", "is")):
        return w[:-1]
    return w


def _words(s: str) -> list[str]:
    return [_singular(w) for w in _norm(s).split() if w not in _FILLER]


# A preposition ends the name of the object: "a laptop computer on a desk" is about a laptop computer.
_PREPOSITIONS = {"on", "in", "with", "at", "near", "under", "by", "from", "inside", "behind", "over", "next",
                 "against", "beside", "among", "into", "onto"}


def _head(text: str) -> str | None:
    """The head noun of a free answer: the last word of its first noun phrase ("barn owl" -> owl)."""
    words = _norm(text).split()
    phrase = []
    for j, w in enumerate(words):
        if phrase and w in _PREPOSITIONS:
            break
        if len(phrase) >= 2 and w in ("and", "or"):  # "academic gown and cap"; but "black and white cat"
            break
        # "a cat sitting on a sofa": a verb in -ing followed by a preposition or an article ends the name too,
        # while "a sewing machine" keeps its -ing word
        nxt = words[j + 1] if j + 1 < len(words) else None
        if phrase and len(w) > 4 and w.endswith("ing") and nxt in _PREPOSITIONS | {"a", "an", "the"}:
            break
        if w not in _FILLER:
            phrase.append(_singular(w))
    return phrase[-1] if phrase else None


def _rank_by_text(text: str, labels: list[str]) -> list[int]:
    """Rank labels by how well a free answer names them, in tiers:
    1. the answer contains one of the label's names, whole, including the answer's head noun
       ("a great white shark" -> great white shark; "a laptop computer on a desk" -> laptop computer);
    2. the answer shares words with a name ("shark" -> the shark classes), the answer's head noun and the
       name's last word counting most ("barn owl" -> great grey owl, not barn);
    3. a name contained whole but without the head noun ("barn" in "barn owl"), below tier 2;
    4. only then, spelling similarity, for typos and variants.
    A word-level tier always beats a spelling one, so "shark" never goes to "hare" nor "bird" to "Briard"."""
    a_words = _words(text)
    a_set = set(a_words)
    a_text = " " + " ".join(a_words) + " "
    a_joined = " ".join(a_words)
    head = _head(text)
    # the answer's runs of up to 4 words, spaces removed: "barber shop" names "barbershop" and vice versa
    a_compact = {"".join(a_words[j:k]) for j in range(len(a_words)) for k in range(j + 1, min(j + 4, len(a_words)) + 1)}
    scored = []
    for i, lab in enumerate(labels):
        best = 0.0
        for syn in lab.split(","):
            s_words = _words(syn)
            if not s_words:
                continue
            s_text = " ".join(s_words)
            named = f" {s_text} " in a_text or "".join(s_words) in a_compact
            has_head = head is None or head in s_words or (head in "".join(s_words) and "".join(s_words) in a_compact)
            if named and has_head:
                best = max(best, 3.0 + len(s_words) / 10)  # named whole; longer names win ties
                continue
            common = a_set & set(s_words)
            if common:
                score = (1.0 + 0.5 * len(common) / len(set(s_words)) + 0.5 * len(common) / len(a_set)
                         + (0.2 if s_words[-1] in common else 0.0) + (0.5 if head in common else 0.0))
                if named:  # the whole name is there, but not the object the answer is about
                    score = min(score, 1.5)
                best = max(best, score)
            elif a_joined:
                best = max(best, 0.9 * difflib.SequenceMatcher(None, s_text, a_joined).ratio())
        scored.append((best, i))
    scored.sort(key=lambda x: -x[0])
    return [i for _, i in scored]


_LETTER_PATTERNS = [
    r"(?i)(?:final answer|answer|réponse|option|choice)\s*(?:is|est|:)?\s*[:\-]?\s*\(?\**\s*([A-Z])\b",
    r"\\boxed\{\s*\(?([A-Z])\)?\s*\}",
    r"^\s*\(?\**([A-Z])\**\)?\s*[\.\):]?\s*$",
    r"^\s*\(?\**([A-Z])\**\)?[\.\):]\s",
    r"\(([A-Z])\)",
]

# In the last-resort search, "I" and "A" are often English words. "I" followed by an apostrophe or a lowercase
# word is the pronoun ("I'm", "I think") unless that word can only follow an option ("I is", "I and J"). "A"
# is the article only at the start of a sentence ("A quick check"): elsewhere the article is lowercase, so a
# capital A is the option ("I'd go with A because...").
_OPTION_NEXT = r"is|seems|appears|looks|matches|fits|remains|because|since|given|and|or"
_PRONOUN_I = re.compile(rf"[’']|[ \t]+(?!(?:{_OPTION_NEXT})\b)[a-z]")
_ARTICLE_A = re.compile(rf"[ \t]+(?!(?:{_OPTION_NEXT}|was|would|could|should|must|can|cannot|does|has|as|for|with)\b)[a-z]")


def _standalone_letters(text: str, valid: set[str]) -> list[str]:
    found = []
    for m in re.finditer(r"\b([A-Z])\b", text):
        letter = m.group(1)
        if letter not in valid or (letter == "I" and _PRONOUN_I.match(text, m.end())):
            continue
        if letter == "A" and _ARTICLE_A.match(text, m.end()):
            before = text[: m.start()].rstrip(" \t\"'“”*_>#-")
            if not before or before[-1] in ".!?:;\n":
                continue
        found.append(letter)
    return found


def extract_letter(text: str, n_choices: int) -> str | None:
    """Find the option letter a model chose. Looks at explicit 'Answer: X' first, then
    a lone letter, then the last standalone capital letter among the options (the words
    "A" and "I" of an English sentence excluded)."""
    text = strip_thinking(text or "")
    valid = set(LETTERS[:n_choices])
    for pat in _LETTER_PATTERNS[:2]:
        found = [m for m in re.findall(pat, text) if m in valid]
        if found:
            return found[-1]
    lines = [ln for ln in text.strip().splitlines() if ln.strip()]
    for line in ([lines[0], lines[-1]] if lines else []):
        for pat in _LETTER_PATTERNS[2:4]:
            m = re.match(pat, line)
            if m and m.group(1) in valid:
                return m.group(1)
    found = [m for m in re.findall(_LETTER_PATTERNS[4], text) if m in valid] or _standalone_letters(text, valid)
    return found[-1] if found else None
