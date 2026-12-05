# 0007 — First JobBackend (open question 1)

Status: accepted for v1

v1 ships two `JobBackend`s:
- `local`: a subprocess per job, with process-group kill;
- `docker`: a container per job, with `--network none`, CPU and memory limits, read-only data mounts, and optional
  `--gpus` when `AUTOPIPE_DOCKER_GPUS=1`.

A single GPU host running the docker backend is the first deployment target. A cloud GPU provider plugs in behind the
same interface (`submit / poll / kill / logs`), and the scheduler and budget logic do not change. The choice of
provider is deferred until pilots show real GPU demand.
