# 0019 Standalone executable (v0.1.0)

**Context.** The user asked for a released executable, so AutoPipe can be used without installing Python.

**Decision.**
- `scripts/build_executable.sh` builds a one-file PyInstaller executable (`packaging/autopipe_main.py`) with the
  CLI and the REST API. The Next.js UI is not bundled (its client-rendered dynamic routes need a server or a
  rework for static export); it runs from source against the executable's API.
- Inside the executable `sys.executable` is AutoPipe itself (`autopipe/_frozen.py`): job subprocesses and the Hermes
  MCP shim run as `autopipe __run-module MODULE ...`; agents' candidates run on the host's Python 3
  (`AUTOPIPE_PYTHON` or `python3` on PATH), always in their own virtualenv; the experiment code hash is derived from
  the version, since there are no source files to hash.
- Exports from the executable bundle no wheel; their Dockerfile installs the release's source archive
  (`SOURCE_URL/archive/refs/tags/vVERSION.tar.gz`). Building wheels or the docker runner image needs a source
  checkout.

**Limits.** Only a Linux x86_64 build (glibc 2.39+), built and tested on Ubuntu 24.04 with a clean environment and
no Python on PATH: validate, a pipeline run, a full offline run with export, the API server, and an agentic run with
the scripted demo agents. macOS and Windows builds are not made yet. Each job re-extracts the one-file executable
(about 125 MB), which adds a little time per job.
