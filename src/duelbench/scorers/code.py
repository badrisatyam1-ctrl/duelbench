"""Run model-written code against tests, in the sandbox."""

from __future__ import annotations

import re
from collections.abc import Callable

from ..sandbox import get_language
from ..types import Outcome, Sample, Score
from ..util import extract_code
from .match import Scorer, answer_text


class SandboxFailure(RuntimeError):
    """The sandbox itself broke: not the model's fault, the item is not scored."""


def default_build(sample: Sample, code: str) -> str:
    tests = sample.metadata.get("tests") or ""
    return f"{code}\n\n{tests}\n"


class Code(Scorer):
    """Pass (1) if the program built from the answer exits with code 0.

    build(sample, code) assembles the program from the extracted code; by default the
    sample's metadata['tests'] is appended after the code.
    """

    name = "code"

    def __init__(self, language: str = "python", build: Callable[[Sample, str], str] | None = None,
                 timeout: float = 30, extract: bool = True, memory_mb: int | None = None):
        self.language = get_language(language)
        self.build = build or default_build
        self.timeout = timeout
        self.extract = extract
        self.memory_mb = memory_mb

    async def __call__(self, sample: Sample, outcome: Outcome, ctx) -> Score:
        text = answer_text(outcome)
        code = extract_code(text, self.language.fence or self.language.name) if self.extract else text
        if not code.strip():
            return Score(0.0, answer="no code", extra={"no_code": 1.0, "timeout": 0.0})
        program = self.build(sample, code)
        sandbox = await ctx.sandbox()
        res = await sandbox.run({self.language.filename: program}, self.language.run, language=self.language,
                                timeout=float(sample.metadata.get("timeout", self.timeout)), memory_mb=self.memory_mb)
        if res.error:
            raise SandboxFailure(res.error)
        passed = res.ok and not any(m in (res.stdout + res.stderr) for m in self.language.fail_markers)
        status = "pass" if passed else ("timeout" if res.timed_out else "fail")
        return Score(1.0 if passed else 0.0, answer=status, explanation=None if passed else res.tail(1200),
                     extra={"no_code": 0.0, "timeout": float(res.timed_out), "exec_s": round(res.duration_s, 3)})


def splice_completion(prompt: str, answer_code: str, stop_tokens: list[str], language: str | None = None) -> str:
    """Rebuild a MultiPL-E style program from a chat answer.

    MultiPL-E prompts end with an open function signature; the original protocol asks a
    base model to continue it, cut at the first stop token, and appends the tests. A chat
    model usually repeats the signature and writes the whole function, so:
      1. if the answer contains the prompt's last line (the signature), keep what follows
         it as the body; otherwise treat the whole answer as the body;
      2. cut the body at the first stop token (end of the function);
      3. return prompt + body (the caller appends the tests, which close the function).
    Two adaptations keep chat models from being penalised for formatting alone: imports
    the answer declares (Rust `use`, Go imports, Java `import`, C++ `#include`...) are
    added to the program, since the prompt's own imports cannot cover them; and when a
    blank line is a stop token (Ruby), blank lines inside the function are dropped first.
    """
    lines = [ln for ln in prompt.rstrip().splitlines() if ln.strip()]
    sig = lines[-1].strip() if lines else ""
    body = answer_code
    if sig:
        pos = answer_code.find(sig)
        if pos >= 0:
            body = answer_code[pos + len(sig):]
        else:  # same function, maybe written slightly differently: find its definition line
            name = _function_name(sig)
            first_word = sig.split()[0] if sig.split() else ""
            ans_lines = answer_code.splitlines(keepends=True)
            candidates = [i for i, ln in enumerate(ans_lines) if name and _defines(ln, name)]
            best = next((i for i in candidates if ln_first_word(ans_lines[i]) == first_word), None)
            if best is None and candidates:
                best = candidates[0]
            if best is not None:
                body = "".join(ans_lines[best + 1 :])
    if "\n\n" in (stop_tokens or []):
        body = "\n".join(ln for ln in body.split("\n") if ln.strip()) + ("\n" if body.endswith("\n") else "")
        body = "\n" + body if not body.startswith("\n") else body
    cut = len(body)
    for tok in stop_tokens or []:
        k = body.find(tok)
        if k >= 0:
            cut = min(cut, k)
    body = body[:cut]
    if language:
        prompt = hoist_imports(language, prompt, answer_code, body)
    sep = "" if prompt.endswith("\n") or body.startswith("\n") else "\n"
    return prompt + sep + body


_IMPORT_LINE = {
    "rust": re.compile(r"^\s*(?:use\s+[\w:{}\s,*]+;|extern\s+crate\s+\w+;)\s*$"),
    "java": re.compile(r"^\s*import\s+(?:static\s+)?[\w.*]+;\s*$"),
    "cpp": re.compile(r"^\s*#\s*include\s*[<\"][^>\"]+[>\"]\s*$"),
    "c": re.compile(r"^\s*#\s*include\s*[<\"][^>\"]+[>\"]\s*$"),
    "javascript": re.compile(r"^\s*(?:import\s.+?from\s+['\"].+?['\"];?|(?:const|let|var)\s+[\w{}\s,]+=\s*"
                             r"require\(.+?\);?)\s*$"),
    "typescript": re.compile(r"^\s*(?:import\s.+?from\s+['\"].+?['\"];?|(?:const|let|var)\s+[\w{}\s,]+=\s*"
                             r"require\(.+?\);?)\s*$"),
    "ruby": re.compile(r"^\s*require(?:_relative)?\s+['\"].+?['\"]\s*$"),
    "php": re.compile(r"^\s*use\s+[\w\\]+(?:\s+as\s+\w+)?;\s*$"),
}


def hoist_imports(language: str, prompt: str, answer: str, body: str) -> str:
    """Add to the prompt the imports an answer declares outside the function."""
    if language == "go":
        pkgs = set(re.findall(r'^\s*import\s+(?:\w+\s+)?"([^"]+)"', answer, re.M))
        for block in re.findall(r"^\s*import\s*\((.*?)\)", answer, re.S | re.M):
            pkgs |= set(re.findall(r'(?:\w+\s+)?"([^"]+)"', block))
        have = set(re.findall(r'"([^"]+)"', (re.search(r"import\s*\((.*?)\)", prompt, re.S) or [None, ""])[1]))
        # only packages the kept code really uses: Go refuses unused imports
        new = [p for p in sorted(pkgs - have) if re.search(rf"\b{re.escape(p.split('/')[-1])}\.", body)]
        if new and re.search(r"import\s*\(", prompt):
            return re.sub(r"(import\s*\(\n)", lambda m: m.group(1) + "".join(f'    "{p}"\n' for p in new), prompt,
                          count=1)
        return prompt
    pattern = _IMPORT_LINE.get(language)
    if pattern is None:
        return prompt
    lines = [ln.strip() for ln in answer.splitlines() if pattern.match(ln)]
    lines = [ln for ln in dict.fromkeys(lines) if ln not in prompt and ln not in body]
    if not lines:
        return prompt
    block = "\n".join(lines) + "\n"
    if language == "php" and prompt.lstrip().startswith("<?php"):
        head, _, rest = prompt.partition("\n")
        return f"{head}\n{block}{rest}"
    return block + prompt


def _defines(line: str, name: str) -> bool:
    sq = "".join(line.split())
    return f"{name}(" in sq or f"def{name}" in sq or f"{name}<-function" in sq


def _function_name(signature: str) -> str | None:
    import re

    m = re.search(r"def\s+([A-Za-z_]\w*[?!]?)", signature)  # Ruby / Python
    if m:
        return m.group(1)
    m = re.match(r"\s*([A-Za-z_.][\w.]*)\s*<-\s*function", signature)  # R
    if m:
        return m.group(1)
    m = re.search(r"([A-Za-z_][\w]*)\s*(?:<[^>]*>)?\s*\(", signature)
    return m.group(1) if m else None


def ln_first_word(line: str) -> str:
    parts = line.strip().split()
    return parts[0] if parts else ""
