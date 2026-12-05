# 0011 — Exported images build without network access

Status: accepted

An export contains:
- the pinned `pipeline.yaml`;
- a `registry.yaml` with only the models it uses, with weights copied into `models/`;
- `manifest.json` provenance: code hash, data and eval versions, seed and metrics;
- `expected/` outputs, recorded at export time with the exported registry;
- the autopipe wheel **plus its dependency wheels**, downloaded for CPython 3.12 / manylinux.

`docker build` therefore needs no package index, which suits air-gapped customers and CI. If a dependency cannot be
bundled, the Dockerfile falls back to an index. M7 checks that the image reproduces `expected/outputs.json`.

v1 fine-tuned heads are small numpy weight files (`.npz`). ONNX/TensorRT export (SPEC §9) applies once torch models
are fine-tuned; the packager's model-copy step is where that conversion goes.
