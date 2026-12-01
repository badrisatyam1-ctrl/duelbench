# Security

duelbench executes code written by the models it evaluates (code benchmarks, agents working in a workspace).
Treat that code as untrusted.

## What protects you

- **Docker backend (default when Docker is available).** Each program runs in a new container that is removed
  afterwards: no network (`--network none`), read-only image, writable temporary file systems only, all Linux
  capabilities dropped, `no-new-privileges`, unprivileged user (`nobody`), memory, CPU and process-count
  limits, a wall-clock timeout. No host directory is mounted: files go in and results come out through
  standard input and output.
- **Seatbelt backend (macOS without Docker).** The program runs on the host under `sandbox-exec` with the
  network denied, writes allowed only in its own temporary directory, and the contents of the home folder
  unreadable except the toolchain directories it needs. macOS cannot limit memory this way; a timeout and a CPU
  limit apply. It uses the host's interpreters and compilers.
- **Local backend.** No isolation at all. It is only used when you pass both `--sandbox local` and
  `--allow-unsafe-exec`.

## What it does not protect against

- Kernel or container-runtime vulnerabilities (a container is not a virtual machine).
- Resource exhaustion of the host beyond the limits above, and on macOS memory exhaustion.
- External agents (`cmd:` contestants with the agent capability) run as normal programs on your machine; only
  the tests of their work run in the sandbox. Sandbox the agent itself if you do not trust it.
- Datasets: `duelbench` reads data files (JSON, CSV, Parquet, images) and never executes dataset scripts or
  unpickles data. Hugging Face models are loaded with `trust_remote_code` disabled unless you enable it.

## Reporting a vulnerability

Please open a private security advisory on the repository (GitHub, "Security" tab, "Report a vulnerability")
rather than a public issue. Include the duelbench version, the backend and a minimal reproduction.
