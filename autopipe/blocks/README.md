# Building-block library

Every block is a typed node in `pipeline.yaml`. Ports are typed (see `autopipe/pipelines/types.py`); the runtime
wires inputs by `block.port` references and checks port types before running. Unbound `media` inputs bind to the
pipeline input, unbound `video` inputs get an implicit decoder. Model choices come from the registry
(`registry://name@version`), never from block code. Params are Pydantic models with `extra=forbid`.

Adding a block: subclass `Block`, declare `inputs` / `outputs` / `Params`, decorate with `@register_block`, add a
unit test and fixture under `tests/`, then regenerate this file with `python scripts/gen_blocks_readme.py`.

| type | inputs (`?` = optional) | outputs | params | what it does |
|---|---|---|---|---|
| `asr` | audio:audio | transcript:transcript | `model` | Speech to text with speaker labels (sidecar captions, or Whisper when installed). |
| `audio_extractor` | video:video | audio:audio | `sample_rate` | Extract a mono wav track with ffmpeg (keeps sidecar captions reachable). |
| `caption_embedder` | captions:captions | embeddings:embeddings | `model` | Embed window captions with a text embedder so they can be searched like clips. |
| `clip_windower` | media:media, shots?:shots | windows:windows | `window_s`, `stride_s`, `fps`, `use_shots` | Cut a video, or every video in a corpus directory, into fixed (or shot-aligned) windows. |
| `debug_sleep` | frames:frames | frames:frames | `seconds` | TEST ONLY: pass frames through after sleeping (used to exercise budget enforcement). |
| `depth_or_homography` | video:video | homography:homography | `mode`, `source`, `image_points`, `world_points` | Ground-plane geometry: image->metres homography from a calibration sidecar (<video>.calib.json) or params. Monocular depth mode is planned, not implemented. |
| `detector` | frames:frames | boxes:boxes | `model`, `classes`, `conf` | Detect objects of the given classes in each frame using a registry model. |
| `event_localizer` | hits:hits | outcome:outcome | `mode`, `success_channel`, `fallback_channel`, `final_window_s`, `success_label`, `failure_label` | Localise a single decisive moment. episode_outcome: success if the success channel holds at the end; otherwise failure time = last on->off transition of the success channel, or else the last onset of the fallback channel. |
| `frame_sampler` | video:video | frames:frames | `mode`, `fps`, `threshold`, `max_frames`, `resize_width` | Sample frames at a fixed fps, on scene changes, or only when there is motion. |
| `image_embedder` | frames:frames | embeddings:embeddings | `model` | Embed individual frames (colour/shape descriptor) - one row per frame. |
| `llm_extractor` | transcript:transcript | items:items | `model`, `instruction`, `granularity` | Extract structured items (e.g. action items) from a transcript with an LLM or patterns. |
| `rule_engine` | tracks?:tracks, boxes?:boxes, homography?:homography | hits:hits | `expr`, `exprs`, `time_tolerance_s` | Evaluate rule expressions (e.g. 'distance(person, forklift) < 2.0') at every timestamp over tracks or raw boxes; ground-plane metres when a homography is connected. |
| `shot_segmenter` | frames:frames | shots:shots | `threshold`, `min_shot_s` | Split frames into shots on large colour-histogram changes. |
| `smoother` | hits:hits | hits:hits | `method`, `window` | Smooth score channels over time with a median / mean / majority window. |
| `temporal_merger` | hits:hits | events:events | `label`, `threshold`, `gap_s`, `min_len_s`, `channel` | Turn per-timestamp scores into events: threshold, merge gaps <= gap_s, drop events < min_len_s. |
| `text_embedder` | queries:queries | query_embeddings:query_embeddings | `model` | Embed text queries (or captions, via caption_embedder) into vectors. |
| `tracker` | boxes:boxes | tracks:tracks | `algo`, `iou_threshold`, `high_conf`, `max_age_s`, `min_hits`, `interpolate` | Associate detections over time into tracks (greedy IoU; 'bytetrack' adds a low-confidence second pass). |
| `vector_index` | embeddings:embeddings, query_embeddings:query_embeddings | retrieval:retrieval | `k` | Exact cosine-similarity index; returns top-k windows per query. |
| `video_clip_embedder` | windows:windows | embeddings:embeddings | `model` | Embed each window of frames into a vector. |
| `video_decoder` | media:media | video:video |  | Open a video (or image, as a 1-frame video) and expose its metadata and sidecar files. |
| `vlm_captioner` | windows:windows | captions:captions | `model`, `prompt`, `frames_per_window` | Caption each window (a few frames) with a VLM. |
| `vlm_classifier` | frames:frames | hits:hits | `model`, `prompt`, `sim_rule`, `classes`, `max_frames` | Ask a vision-language model a yes/no question about each frame; outputs P(yes) per timestamp. |

## Model backends

Detector backends live in `backends/detectors.py`: `color_seg`, `motion_fg`, `blob_head` (fine-tuned heads),
`shelf_gaps`, `dark_regions`, `ultralytics`. Registry entries marked `simulated: true` are classical-CV stand-ins so
the platform runs offline and deterministically (decision 0002). Real backends (Claude VLM / captioner / extractor /
judge, YOLO, faster-whisper) are registered next to them and become available when their requirements are met.

## Rule expressions (`rule_engine`)

A small sandboxed expression language, parsed with `ast` with a whitelist of node types. Bare names are class
labels. Functions: `distance(a, b)` (ground-plane metres when a homography is connected, else pixels),
`pixel_distance`, `near(a, b, k)` (foot points closer than k x box height), `present(a)`, `count(a)`, `x(a)`, `y(a)`
(normalised centre), `height(a)`, `width(a)`, `overlap(a, b)`, `rise(a)` (how far `a` rose above its lowest point so
far), `abs`, `min`, `max`. Example: `distance(person, forklift) < 2.0`.
