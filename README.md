# STT API server

A local speech recognition service with the OpenAI audio transcription API. It runs GigaAM and TinyASR models, tells
speakers apart and can rate the emotion of each speaker turn.

![Client Interface](client.png)

## Features

- OpenAI-compatible `/v1/audio/transcriptions`, works with the OpenAI SDK
- Several models in one process, chosen by the `model` parameter
- Speakers and the emotion of speaker turns
- Response formats: `json`, `text`, `verbose_json`, `srt`, `vtt`, and `diarized_json` for models with speakers
- Word and segment timestamps
- Asynchronous requests
- CUDA, Apple Silicon (MPS) or CPU
- Built-in web client and a history of results

## Requirements

- FFmpeg
- Python 3.12+ for a run without Docker
- An NVIDIA GPU is optional but much faster

## Installation

### Docker

`docker-compose.yml` is the setup of our own server: it reads `config.orange.json`, mounts model folders from the host and expects
NVIDIA GPUs. Change the config name and the volumes to yours, then:

```bash
git clone https://github.com/kreolsky/stt-api-server.git
cd stt-api-server
docker compose up -d --build
```

### Without Docker

`./server.sh` creates a conda environment `whisper-api`, installs the dependencies and starts the service with `config.json`;
`./server.sh --update` also updates the dependencies. By hand:

```bash
conda create -n whisper-api python=3.12
conda activate whisper-api
pip install -r requirements.txt -c constraints.txt
python server.py --config config.json
```

GigaAM weights are downloaded to `~/.cache/gigaam` on the first start.

## Configuration

The service reads one JSON file, `config.json` by default. An unknown, missing or wrong key stops the start with a message that
names it. A minimal config:

```json
{
  "default_model": "gigaam",
  "engines": {
    "gigaam": {
      "backend": "gigaam",
      "enabled": true,
      "variant": "v4_rnnt",
      "device_id": 0,
      "models": {
        "gigaam": { "head": "e2e" },
        "gigaam-raw": { "head": "raw" }
      }
    }
  },
  "aliases": { "whisper-1": "gigaam" }
}
```

| Parameter | Default | Description |
|-----------|---------|-------------|
| `default_model` | required | Model for requests without `model` |
| `engines` | required | Sets of weights to load, see below |
| `aliases` | none | Extra names that lead to a model |
| `speakers`, `emotion` | none | See [Speakers and emotion](#speakers-and-emotion) |
| `version` | `1.0.0` | Version shown in `/health` |
| `service_port` | 5042 | Port |
| `max_file_size_mb` | 500 | Larger uploads get 413 |
| `max_audio_hours` | 12 | Longer recordings get 400 |
| `max_queue` | 64 | Requests that may wait for one engine; the rest get 503 |
| `transcription_timeout_s` | 300 | Longest wait of a synchronous request, then 504 |
| `shutdown_timeout_s` | 110 | How long a stopping service waits for started jobs |
| `enable_history` | true | Save results to `history/` |
| `max_history_days` | 30 | Days to keep them, 0 keeps them forever |
| `log_level`, `log_file` | `INFO`, `logs/whisper_api.log` | Logging |
| `request_logging.exclude_endpoints` | `/health`, `/static` | Paths left out of the request log |

### Engines and models

An engine is one set of weights. It handles requests one at a time and has its own queue. Its keys:

- `backend` — `gigaam` or `tinyasr`;
- `enabled` — a disabled engine is checked but not loaded, and its models are unknown to clients;
- `models` — public model names with their options;
- `language` — optional, the language for requests that do not name one;
- the backend's own keys.

If the engine of the default model fails to load, the service does not start. Any other failed engine is skipped and listed in
`failed_engines` of `/health`.

### GigaAM

`variant` is `v4_rnnt` (Russian) or `multilingual_v2_rnnt`; `device_id` is the index of the CUDA GPU, 0 if
not set; if there is no such GPU, the engine fails to load. Each model picks a `head`: `e2e` gives text
with punctuation and numbers, `raw` gives plain lowercase words. Both heads share one copy of the weights.

### TinyASR (CPU)

[TinyASR](https://github.com/dkaraush/tinyasr) runs on the CPU, for English, Russian
and Ukrainian. The `Dockerfile` builds `libtinyasr.so`; outside Docker, build it from the same
pinned commit. The models are the `en-ru-uk.tzf`, `silero_vad.onnx` and `tinylid.bin` files from
the Hugging Face repo `TelegramMessenger/TinyASR`, unpacked with `gunzip`.

```json
"tinyasr": {
  "backend": "tinyasr",
  "enabled": true,
  "lib_path": "/usr/local/lib/libtinyasr.so",
  "model_path": "/path/to/en-ru-uk.tzf",
  "vad_path": "/path/to/silero_vad.onnx",
  "lid_path": "/path/to/tinylid.bin",
  "threads": 4,
  "models": { "tinyasr": {} }
}
```

A supported `language` in the request (`en`, `ru`, `uk`) is used as is. Otherwise the language
is detected once, from the first minute, and applies to the whole file.

## Web interface

The service includes a user-friendly web interface accessible at:
```
http://localhost:5042/
```

The interface allows you to:
- Upload audio files via drag-and-drop or file picker
- Upload multiple files for sequential processing
- Listen to the uploaded audio
- Edit the transcription text if needed
- Download results as TXT or JSON or copy results to clipboard
- View API request/response details for debugging

## API usage

### Health check

```bash
curl http://localhost:5042/health
```

### Get available models

Lists every available model:

```bash
curl http://localhost:5042/v1/models
```

### Transcribe an audio file (OpenAI-compatible)

```bash
curl -X POST http://localhost:5042/v1/audio/transcriptions \
  -F file=@audio.mp3
```

Any format that FFmpeg reads from a WAV, MP3, OGG, FLAC, AAC, MP4/M4A/3GP or Matroska/WebM file is accepted, video included.

| Field | Description |
|-------|-------------|
| `file` | Required |
| `model` | A name from `/v1/models` or an alias; without it, the default model. An unknown name gives 404 |
| `language` | Language code; ignored if the model does not support it |
| `response_format` | `json` (default), `text`, `verbose_json`, `srt`, `vtt`, `diarized_json` |
| `timestamp_granularities[]` | `segment` (default), `word`; for `verbose_json` |
| `return_timestamps` | `true` adds `segments` to `json` |
| `temperature` | Accepted for compatibility, has no effect |

```bash
curl -X POST http://localhost:5042/v1/audio/transcriptions \
  -F file=@audio.mp3 \
  -F model=tinyasr \
  -F language=en \
  -F response_format=srt
```

Errors have the OpenAI shape: `{"error": {"message", "type", "param", "code"}}`.

### Transcribe asynchronously

Submit a file for background transcription and receive a task ID:

```bash
curl -X POST http://localhost:5042/v1/audio/transcriptions/async \
  -F file=@audio.mp3
```

Response:
```json
{"task_id": "abc123..."}
```

The fields are the same. Tasks are kept in memory: a restart loses them.

### Get async task status

```bash
curl http://localhost:5042/v1/tasks/<task_id>
```

Response when completed:
```json
{"task_id": "abc123...", "status": "completed", "result": {...}}
```

Possible statuses: `pending`, `running`, `completed`, `failed`. A finished task is kept for an hour.

## Speakers and emotion

A model with speakers, such as `gigaam-speakers`, also tells who is speaking. Ask for
`response_format=diarized_json` to get one segment per speaker turn:

```bash
curl -X POST http://localhost:5042/v1/audio/transcriptions \
  -F file=@call.mp3 \
  -F model=gigaam-speakers \
  -F response_format=diarized_json \
  -F "include[]=emotion"
```

- Models with speakers accept `json`, `text`, `diarized_json`, `srt` and `vtt`. In `json` and `text` the text is split into
  turns such as `[00:12–00:15] Говорящий 2: ...`.
- Every subtitle names its speaker, `Говорящий 2: ...` in `srt` and `<v Говорящий 2>...` in `vtt`, and never mixes the
  words of two speakers.
- `num_speakers`, `min_speakers`, `max_speakers` (1 to 50) are optional limits on the number of speakers.
- `include[]=emotion` (or `include=emotion`) adds the emotion of each turn, only with `diarized_json`. Without it the
  answer has no `emotion` fields.

One segment of the answer:

```json
{
  "type": "transcript.text.segment",
  "id": "seg_3",
  "speaker": "B",
  "start": 12.4,
  "end": 15.1,
  "text": "...",
  "emotion": {"angry": 0.91, "sad": 0.0, "neutral": 0.08, "positive": 0.01}
}
```

The four numbers are probabilities that add up to 1, apart from rounding. The service does not pick a winner:
choose the threshold yourself. A turn shorter than 1 second has no `emotion` field, because the model is
confidently wrong there. A turn longer than 10 seconds is rated in parts and gets their mean, so a short outburst
in a long monologue is smoothed out.

### How far to trust the emotion

Treat it as a hint, not as a fact about the speaker:

- On 198 clips of acted Russian speech the most probable emotion was right in 53% of cases. Accuracy on real
  calls has not been measured.
- A high number is not a guarantee: above 0.9 the emotion was right in only 60% of cases.
- Sadness is mostly missed: 7 of 32 sad clips were recognized.
- A neutral rating does not mean calm speech: other emotions are often rated neutral.
- If a turn is given to the wrong speaker, its emotion is too.

### When the request is refused

`include[]=emotion` gives a 400 error with `param` = `include` if:

- the model has no speakers;
- `response_format` is not `diarized_json`;
- emotion is not configured on the server, or its model failed to load (then `/health` lists `emotion` in
  `failed_engines`).

Other values of `include` are ignored.

### Turning speakers and emotion on

Speakers need the weights of pyannote community-1 in a local folder. `models` maps a new name to the model that recognizes the words;
longer recordings than `max_audio_hours` get 400.

```json
"speakers": {
  "enabled": true,
  "weights_path": "/path/to/pyannote-community-1",
  "device_id": 0,
  "max_audio_hours": 3,
  "models": { "gigaam-speakers": "gigaam" }
}
```

For emotion add the section below. It needs an enabled `speakers` section; without `emotion` nothing extra is loaded.

```json
"emotion": { "enabled": true, "device_id": 1 }
```

The GigaAM `emo` weights (484 MB) are downloaded to `~/.cache/gigaam` on the first start if they are not there. When history
is on, it keeps the emotions of the requests that asked for them, for the same `max_history_days`.

## Response format

### `json`

```json
{
  "text": "Transcribed text content",
  "processing_time": 2.34,
  "duration_seconds": 10.5,
  "model": "gigaam"
}
```

### With `return_timestamps=true`

```json
{
  "segments": [
    {
      "start_time_ms": 0,
      "end_time_ms": 5000,
      "text": "First segment of text"
    },
    {
      "start_time_ms": 5000,
      "end_time_ms": 10000,
      "text": "Second segment of text"
    }
  ],
  "text": "First segment of text Second segment of text",
  "processing_time": 3.45,
  "duration_seconds": 10.5,
  "model": "gigaam"
}
```

## Other details

### Device

The service takes a CUDA GPU (`device_id`), else Apple Silicon MPS, else the CPU. If the machine has CUDA but no GPU with that index,
the model does not move to another GPU: its engine fails to load, see [Engines and models](#engines-and-models). TinyASR always runs on the CPU.

### Transcription history

When `enable_history` is set to `true`, transcription results are saved in a `history` folder organized by date. Each transcription is saved as a JSON file with the format:
```
history/
└── YYYY-MM-DD/
    └── timestamp_filename_xxxx.json
```

## Development

Code layout: `CLAUDE.md`. Tests: `.claude/rules/testing.md`.
