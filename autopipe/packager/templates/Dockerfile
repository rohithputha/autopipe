# Exported AutoPipe pipeline: {{TITLE}} ({{PIPELINE_ID}})
FROM python:3.12-slim
RUN apt-get update && apt-get install -y --no-install-recommends ffmpeg && rm -rf /var/lib/apt/lists/*
WORKDIR /app
COPY wheels/ /app/wheels/
# dependency wheels are bundled at export time, so this works without network access
# (exports made by the standalone executable bundle no wheel: the image installs that release's source instead)
RUN pip install --no-cache-dir --no-index --find-links /app/wheels autopipe \
    || pip install --no-cache-dir --find-links /app/wheels autopipe \
    || pip install --no-cache-dir "{{AUTOPIPE_SOURCE}}"
COPY . /app/
ENV AUTOPIPE_HOME=/app/home \
    AUTOPIPE_REGISTRY_FILES=/app/registry.yaml \
    AUTOPIPE_OFFLINE=1 \
    PYTHONUNBUFFERED=1
EXPOSE 8080
ENTRYPOINT ["autopipe"]
CMD ["serve", "--pipeline", "/app/pipeline.yaml", "--host", "0.0.0.0", "--port", "8080"]
