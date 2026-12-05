# {{TITLE}}

Exported by AutoPipe. Pipeline `{{PIPELINE_ID}}`; provenance in `manifest.json`.

## Build

    docker build -t my-pipeline .

## HTTP API

    docker run -p 8080:8080 my-pipeline
    curl -F file=@video.mp4 http://localhost:8080/process      # upload
    curl -H 'content-type: application/json' -d '{"path": "/data/video.mp4"}' http://localhost:8080/process

`POST /process` returns the pipeline outputs as JSON. `GET /health` returns the pipeline id.
Sidecar files (e.g. `<name>.calib.json`) can be uploaded with extra `sidecar` form fields.

## Batch CLI

    docker run -v $PWD/data:/data my-pipeline run /app/pipeline.yaml --input /data/video.mp4 --out /data/out.json
    docker run -v $PWD/data:/data my-pipeline batch /app/pipeline.yaml --input-dir /data --out-dir /data/out

## Check the export

`expected/outputs.json` holds this pipeline's outputs on `expected/<sample>`, recorded at export time:

    docker run my-pipeline run /app/pipeline.yaml --input /app/expected/<sample> --out /dev/stdout
