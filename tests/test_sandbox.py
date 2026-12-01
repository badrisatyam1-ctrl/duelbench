import asyncio
import platform

import pytest

from duelbench.sandbox import get_language, get_sandbox, seatbelt_available

PROBE = r'''
import os, socket, sys
res = {}
try:
    socket.create_connection(("1.1.1.1", 80), timeout=3); res["network"] = "open"
except Exception: res["network"] = "blocked"
try:
    open(os.path.join(sys.argv[1], "duelbench_probe.txt"), "w"); res["write_home"] = "open"
except Exception: res["write_home"] = "blocked"
try:
    os.listdir(sys.argv[1]); res["list_home"] = "open"
except Exception: res["list_home"] = "blocked"
open("ok.txt", "w").write("ok"); res["workdir"] = open("ok.txt").read()
print(res)
'''


@pytest.mark.skipif(not seatbelt_available(), reason="macOS only")
def test_seatbelt_blocks_network_and_home(tmp_path):
    from pathlib import Path

    async def go():
        sb = await get_sandbox("seatbelt")
        return await sb.run({"main.py": PROBE}, f"python3 main.py {Path.home()}", language=get_language("python"))

    r = asyncio.run(go())
    assert r.exit_code == 0, r.stderr
    assert "'network': 'blocked'" in r.stdout and "'write_home': 'blocked'" in r.stdout
    assert "'list_home': 'blocked'" in r.stdout and "'workdir': 'ok'" in r.stdout


@pytest.mark.skipif(not seatbelt_available(), reason="macOS only")
def test_seatbelt_timeout_kills():
    async def go():
        sb = await get_sandbox("seatbelt")
        return await sb.run({"main.py": "while True: pass"}, "python3 main.py", language=get_language("python"),
                            timeout=2)

    r = asyncio.run(go())
    assert r.timed_out or r.exit_code != 0


def test_unsafe_local_needs_explicit_flag():
    if platform.system() == "Darwin":
        pytest.skip("macOS falls back to Seatbelt")

    async def go():
        return await get_sandbox("local", allow_unsafe=False)

    with pytest.raises(RuntimeError):
        asyncio.run(go())


PROGRAMS = {
    "python": ("assert 1 + 1 == 2", "assert 1 + 1 == 3"),
    "javascript": ("const a = require('node:assert'); a.strictEqual(1 + 1, 2);", "require('node:assert').strictEqual(1, 2);"),
    "typescript": ("const x: number = 2;\nif (x !== 2) { throw new Error('bad'); }", "throw new Error('bad');"),
    "rust": ("fn main() { assert_eq!(1 + 1, 2); }", "fn main() { assert_eq!(1, 2); }"),
    "go": ("package main_test\nimport \"testing\"\nfunc TestX(t *testing.T) { if 1+1 != 2 { t.Fatal(\"x\") } }",
           "package main_test\nimport \"testing\"\nfunc TestX(t *testing.T) { t.Fatal(\"bad\") }"),
    "cpp": ("#include <cassert>\nint main() { assert(1 + 1 == 2); }", "#include <cassert>\nint main() { assert(false); }"),
    "java": ("class Problem { public static void main(String[] a) { assert 1 + 1 == 2; } }",
             "class Problem { public static void main(String[] a) { assert false; } }"),
    "ruby": ("raise 'x' unless 1 + 1 == 2", "raise 'bad'"),
    "php": ("<?php if (1 + 1 != 2) { throw new Exception('x'); }", "<?php throw new Exception('bad');"),
    "bash": ("[ $((1 + 1)) -eq 2 ]", "exit 1"),
}


@pytest.mark.docker
@pytest.mark.parametrize("lang", sorted(PROGRAMS))
def test_docker_language_runners(lang):
    good, bad = PROGRAMS[lang]
    language = get_language(lang)

    async def go(src):
        sb = await get_sandbox("docker")
        await sb.prepare([language])
        return await sb.run({language.filename: src}, language.run, language=language, timeout=60)

    ok = asyncio.run(go(good))
    assert ok.ok, ok.tail()
    ko = asyncio.run(go(bad))
    assert not ko.ok


@pytest.mark.docker
def test_docker_has_no_network():
    async def go():
        sb = await get_sandbox("docker")
        code = "import socket\ntry:\n    socket.create_connection(('1.1.1.1', 80), timeout=3); print('open')\n" \
               "except Exception:\n    print('blocked')\n"
        return await sb.run({"main.py": code}, "python3 main.py", language=get_language("python"))

    r = asyncio.run(go())
    assert r.stdout.strip() == "blocked"


def test_go_uses_the_prewarmed_build_cache():
    go = get_language("go")
    assert "/opt/gocache" in go.run and go.run.endswith("go test main_test.go")
    assert go.local_run == "go test main_test.go"  # without Docker (Seatbelt) the host's toolchain is used as is
    assert go.dockerfile and "GOCACHE=/opt/gocache" in go.dockerfile
    assert "'\t\"testing\"'" in go.dockerfile  # imported by name, not blank: the warm-up file uses *testing.T
