# 0008 — The exported server runs the pipeline in the request

Status: accepted

SPEC §12 says long-running work never runs in API handlers. That applies to the **platform** API, where all
experiment and fine-tune work goes through `JobBackend`. The **exported pipeline's** `POST /process` is the product
itself and runs inference in FastAPI's threadpool. Batch workloads should use the image's `autopipe batch` CLI.
