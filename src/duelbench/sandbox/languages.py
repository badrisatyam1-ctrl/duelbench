"""How to compile and run a program in each supported language.

Commands follow the MultiPL-E evaluation scripts (Cassano et al., 2023) so that
results are comparable with published numbers: same compilers, flags, test
conventions and pass criterion (exit code 0).
"""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass(frozen=True)
class Language:
    name: str
    aliases: tuple[str, ...]
    filename: str
    image: str
    run: str
    dockerfile: str | None = None
    local_bins: tuple[str, ...] = ()
    local_run: str | None = None
    env: dict = field(default_factory=dict)
    memory_mb: int = 1024
    fail_markers: tuple[str, ...] = ()
    fence: str = ""


_PY_DOCKERFILE = "FROM python:3.12-slim\nRUN pip install --no-cache-dir numpy\n"
_JAVA_DOCKERFILE = (
    "FROM eclipse-temurin:21-jdk\n"
    "ADD https://repo1.maven.org/maven2/org/javatuples/javatuples/1.2/javatuples-1.2.jar /opt/javatuples-1.2.jar\n"
    "RUN chmod 644 /opt/javatuples-1.2.jar\n"
)
# Go compiles the standard library packages a test imports, and the container starts with an empty build cache:
# on a small CPU that alone took more than 60 s. The image carries a cache warmed with the packages MultiPL-E
# programs use, copied into the (writable) /tmp at start; a package missing from it is simply compiled as before.
_GO_WARM = ("fmt", "math", "strings", "sort", "strconv", "reflect", "os", "bytes", "regexp", "unicode",
            "unicode/utf8", "container/heap", "container/list", "math/big", "math/bits", "math/cmplx", "math/rand",
            "crypto/md5", "crypto/sha256", "encoding/hex", "encoding/json", "errors", "sync", "time", "bufio", "io",
            "slices", "maps")
_GO_WARM_SRC = ["package main_test", "import (", '\t"testing"'] + [f'\t_ "{p}"' for p in _GO_WARM] + [
    ")", "func TestWarm(t *testing.T) {}"]
_GO_DOCKERFILE = (
    "FROM golang:1\n"
    "RUN mkdir -p /opt/gocache /tmp/warm && cd /tmp/warm && printf '%s\\n' "
    + " ".join("'" + line.replace("'", "") + "'" for line in _GO_WARM_SRC)
    + " > main_test.go && GOCACHE=/opt/gocache GOTOOLCHAIN=local go test main_test.go && chmod -R a+rX /opt/gocache"
    " && rm -rf /tmp/warm\n"
)
_GO_RUN = "mkdir -p /tmp/gocache && cp -r /opt/gocache/. /tmp/gocache/ && go test main_test.go"
_TS_DOCKERFILE = "FROM node:22-slim\nRUN npm install -g typescript@5\n"

LANGUAGES: dict[str, Language] = {}


def _add(lang: Language) -> None:
    LANGUAGES[lang.name] = lang
    for a in lang.aliases:
        LANGUAGES[a] = lang


_add(Language("python", ("py", "python3"), "main.py", "duelbench/sandbox-python:3.12", "python3 main.py",
              dockerfile=_PY_DOCKERFILE, local_run="{python} main.py", fence="python"))
_add(Language("javascript", ("js", "node"), "main.js", "node:22-slim", "node main.js", local_bins=("node",),
              fence="javascript"))
_add(Language("typescript", ("ts",), "main.ts", "duelbench/sandbox-typescript:22",
              "tsc --target esnext main.ts && node main.js", dockerfile=_TS_DOCKERFILE,
              local_bins=("tsc", "node"), fence="typescript"))
_add(Language("rust", ("rs",), "main.rs", "rust:1-slim", "rustc main.rs -o main && ./main", local_bins=("rustc",),
              fence="rust"))
_add(Language("go", ("golang", "go_test.go"), "main_test.go", "duelbench/sandbox-go:1", _GO_RUN,
              dockerfile=_GO_DOCKERFILE, local_run="go test main_test.go", local_bins=("go",), env={"GOCACHE": "/tmp/gocache", "GOPATH": "/tmp/gopath", "GOTOOLCHAIN": "local"},
              fence="go"))
_add(Language("cpp", ("c++", "cc"), "main.cpp", "gcc:14", "g++ main.cpp -o main -std=c++17 && ./main",
              local_bins=("g++",), fence="cpp"))
_add(Language("c", (), "main.c", "gcc:14", "gcc main.c -o main -std=c11 -lm && ./main", local_bins=("gcc",),
              fence="c"))
_add(Language("java", (), "Problem.java", "duelbench/sandbox-java:21",
              "javac -encoding UTF8 -cp /opt/javatuples-1.2.jar -d . Problem.java && "
              "java -ea -cp .:/opt/javatuples-1.2.jar Problem",
              dockerfile=_JAVA_DOCKERFILE, local_bins=(), memory_mb=1536, fence="java"))
_add(Language("ruby", ("rb",), "main.rb", "ruby:3.3-slim", "ruby main.rb", local_bins=("ruby",), fence="ruby"))
_add(Language("php", (), "main.php", "php:8.3-cli", "php main.php", local_bins=("php",),
              fail_markers=("PHP Parse error",), fence="php"))
_add(Language("bash", ("sh", "shell"), "main.sh", "debian:bookworm-slim", "bash main.sh", local_bins=("bash",),
              fence="bash"))
_add(Language("julia", ("jl",), "main.jl", "julia:1", "julia main.jl", local_bins=("julia",),
              env={"JULIA_DEPOT_PATH": "/tmp/julia:"}, memory_mb=2048, fence="julia"))
_add(Language("r", (), "main.r", "r-base:latest", "Rscript main.r", local_bins=("Rscript",), fence="r"))


def get_language(name: str) -> Language:
    lang = LANGUAGES.get(name.lower())
    if lang is None:
        supported = sorted({lg.name for lg in LANGUAGES.values()})
        raise ValueError(f"unsupported language '{name}'. Supported: {', '.join(supported)}")
    return lang


def supported() -> list[str]:
    return sorted({lg.name for lg in LANGUAGES.values()})
