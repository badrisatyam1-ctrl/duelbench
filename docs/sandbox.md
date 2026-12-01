# The sandbox

Code benchmarks and workspace agents execute code written by the models under test. That code is untrusted:
a model can write `rm -rf ~` by mistake, loop forever, or exhaust memory. duelbench therefore never runs it
directly; it goes through a sandbox backend, chosen with `--sandbox` (default `auto`: Docker if the daemon
answers, otherwise Seatbelt on macOS, otherwise an error).

## Docker (Linux, macOS, Windows)

Each program runs in a new container, removed afterwards:

```text
docker run --rm -i --network none --read-only
  --tmpfs /tmp:rw,exec,nosuid,size=512m --tmpfs /work:rw,exec,nosuid,size=256m,mode=1777
  --security-opt no-new-privileges --cap-drop ALL --pids-limit 256 --user 65534:65534
  --memory 1024m --memory-swap 1024m --cpus 1 <image> sh -c "tar -xf - -C /work && <command>"
```

The memory limit depends on the language (1 GB for most, 1.5 GB for Java, 2 GB for Julia). HumanEval+ and MBPP+
use 4 GB, the limit of EvalPlus's own grader: one MBPP+ reference solution peaks at 2.2 GB.

The program and its tests are sent as a tar archive on standard input; nothing from the host is mounted. A
wall-clock timeout kills the container. Workspace agents get one container per item for the whole episode
(`docker run -d ... sleep`, then `docker exec` for each command), destroyed at the end.

Images are pulled or built once, before any timing, and their ids are recorded in the report: official images
for most languages (`node:22-slim`, `rust:1-slim`, `gcc:14`, `ruby:3.3-slim`, `php:8.3-cli`,
`debian:bookworm-slim`, `julia:1`, `r-base`), and four small images built locally from tiny Dockerfiles:
Python with numpy (needed by EvalPlus tests), Node with TypeScript, Temurin JDK with javatuples (needed by
MultiPL-E's Java tests), and Go (`golang:1` plus a build cache of the standard library, 65 MB). Go starts every
container with an empty cache and recompiles the packages a test imports: on a 1 GHz CPU that took about 60 s, the
whole time limit, and made Go runs fail at random. With the warmed cache a test takes about 1.5 s; the cache is
copied into the container's `/tmp` at start, so the image stays read-only. Expect a few GB of images if you
evaluate every language.

`--sandbox-jobs N` sets how many programs run at once (default: half the CPU cores).

## Seatbelt (macOS without Docker)

The program runs on the host under `sandbox-exec` with a generated profile:

- `(deny network*)`: no network at all;
- writes denied everywhere except the program's own temporary directory;
- the contents of the home folder unreadable, except the toolchains it needs (the Python running duelbench,
  `~/.rustup`, `~/.cargo`, uv-managed Pythons...);
- a CPU-time limit (`ulimit -t`) and a wall-clock timeout that kills the whole process group.

It uses the host's interpreters and compilers, so only installed languages work (the report says which are
missing), and macOS offers no memory limit this way. Seatbelt is deprecated by Apple but still shipped and used
by several development tools; treat it as a seat belt, not as a container.

## Local (no isolation)

`--sandbox local --allow-unsafe-exec` runs programs as plain subprocesses in a temporary directory, with CPU and
(on Linux) memory limits. Use it only for code you trust, for instance your own reference solutions.

## External agents

A `cmd:` agent contestant runs on your machine with your permissions: duelbench only sandboxes the *tests* of its
work. Run untrusted agents inside their own container or virtual machine.

## Checking it on your machine

```bash
pytest tests/test_sandbox.py              # Seatbelt probes on macOS: network, home folder, writes, timeout
pytest -m docker tests/test_sandbox.py    # Docker: no network, and every language runner on a passing and a failing program
```
