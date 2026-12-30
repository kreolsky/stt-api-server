# STT API server

A local, OpenAI-compatible speech recognition API service with pluggable ASR backends (GigaAM, TinyASR). This service provides a straightforward way to transcribe audio files in various formats with high accuracy and is designed to be compatible with the OpenAI audio transcription API.

![Client Interface](client.png)

## Features

- 🔊 High-quality speech recognition using GigaAM and TinyASR models
- 🌐 OpenAI-compatible API endpoints
- 🚀 Hardware acceleration support (CUDA, MPS)
- 📊 Optional timestamp generation for word-level alignment
- 🎧 Convenient built-in client with text editing and audio playback capabilities
- 📱 Responsive web interface included
- 📝 Transcription history logging

## Requirements

- Python 3.12+ recommended
- CUDA-compatible GPU (optional, for faster processing)
- FFmpeg for audio processing

## Installation

### Using server.sh (recommended)

1. Clone the repository:
```bash
git clone https://github.com/kreolsky/stt-api-server.git
cd stt-api-server
```

2. Run the server script with the update flag to create and set up the conda environment:
```bash
chmod +x server.sh
./server.sh --update
```

This will:
- Create a conda environment named "whisper-api" with Python 3.12
- Install all required dependencies
- Start the service

### Manual installation

1. Create and activate a conda environment:
```bash
conda create -n whisper-api python=3.12
conda activate whisper-api
```

2. Install the required dependencies:
```bash
pip install -r requirements.txt
```

3. Start the service:
```bash
python server.py
```

## Configuration

The service is configured through the `config.json` file:

```json
{
    "service_port": 5042,
    "model_type": "gigaam",
    "loaded_models": ["gigaam"],
    "models": {
        "gigaam": {"variant": "v4_rnnt", "device_id": 0, "head": "e2e"}
    },
    "enable_history": true,
    "max_history_days": 30,
    "return_timestamps": false,
    "file_validation": {
        "max_file_size_mb": 500,
        "allowed_extensions": [".wav", ".mp3", ".ogg", ".flac", ".m4a", ".oga", ".aac", ".webm"],
        "allowed_mime_types": ["audio/wav", "audio/mpeg", "audio/ogg", "audio/flac", "audio/mp4", "audio/x-m4a", "audio/aac", "audio/webm"]
    },
    "log_level": "INFO",
    "log_file": "logs/whisper_api.log",
    "request_logging": {
        "exclude_endpoints": ["/health", "/static"]
    }
}
```

### Configuration parameters

| Parameter | Description |
|-----------|-------------|
| `service_port` | Port on which the service will run |
| `model_type` | Required. Default model for requests without a `model` parameter |
| `loaded_models` | List of model names to load at startup (the simultaneously-available set). Omit for the legacy single-model behaviour |
| `enable_history` | Whether to save transcription history (true/false) |
| `max_history_days` | Number of days to keep transcription history before rotation |
| `return_timestamps` | Whether to return timestamps in the transcription |
| `device_id` | CUDA device index per model (set inside each `models.<name>` section) |
| `file_validation.max_file_size_mb` | Maximum allowed file size in megabytes |
| `file_validation.allowed_extensions` | List of accepted audio file extensions |
| `file_validation.allowed_mime_types` | List of accepted MIME types |
| `log_level` | Logging level (DEBUG, INFO, WARNING, ERROR) |
| `log_file` | Path to the log file |
| `request_logging.exclude_endpoints` | Endpoints excluded from request logging |

### Multiple models (multi-GPU)

The server can load several transcribers in one process, each pinned to its own
GPU. Requests without `model` go to the default; requests with `model=<name>`
are routed to the matching loaded model.

Three top-level knobs in `config.json` drive this:

- `model_type` — the **default** model.
- `loaded_models` — the **list of model names to instantiate at startup**.
- `device_id` inside each `models.<name>` section — **which GPU** that model runs on.

```json
{
  "model_type": "gigaam",
  "loaded_models": ["gigaam", "tinyasr"],
  "models": {
    "gigaam":  { "variant": "v4_rnnt", "device_id": 0, "head": "e2e" },
    "tinyasr": { "...": "CPU only, no device_id; see the TinyASR section below" }
  }
}
```

Notes:

- An old config without `loaded_models` behaves exactly as before — one model.
- `model_type` is always implicitly part of `loaded_models` (prepended if missing)
  and must have a `models.<name>` section (startup fails fast otherwise).
- A `loaded_models` entry without a `models.<name>` section is logged and skipped.
- `max_concurrent_inference` is applied per transcriber instance, so each GPU
  gets its own limit. Startup takes roughly as long as loading all models
  sequentially — expect a longer window before `/health` turns green.
- `CUDA_VISIBLE_DEVICES` must **not** be restricted for the service on a
  multi-GPU host — all GPUs must be visible.

### TinyASR (CPU)

`tinyasr` runs [TinyASR](https://github.com/dkaraush/tinyasr) on the CPU, for English, Russian
and Ukrainian. The `Dockerfile` builds `libtinyasr.so`; outside Docker, build it from the same
pinned commit. The models are the `en-ru-uk.tzf`, `silero_vad.onnx` and `tinylid.bin` files from
the Hugging Face repo `TelegramMessenger/TinyASR`, unpacked with `gunzip`.

```json
"tinyasr": {
  "lib_path": "/usr/local/lib/libtinyasr.so",
  "model_path": "/path/to/en-ru-uk.tzf",
  "vad_path": "/path/to/silero_vad.onnx",
  "lid_path": "/path/to/tinylid.bin",
  "threads": 4,
  "language": "auto"
}
```

- All keys except `language` are required. Keep `"language": "auto"`: without it, a request
  that names no language is recognized as English, and speech in another language is lost.
- A supported `language` in the request (`en`, `ru`, `uk`) is used as is. Otherwise the language
  is detected once, from the first minute, and applies to the whole file.
- `prompt` and `temperature` are ignored. Timestamps are per word.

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

Lists every model loaded at startup (one entry per `loaded_models` entry):

```bash
curl http://localhost:5042/v1/models
```

### Transcribe an audio file (OpenAI-compatible)

```bash
curl -X POST http://localhost:5042/v1/audio/transcriptions \
  -F file=@audio.mp3
```

A request without a `model` parameter is routed to the default model
(`config.model_type`). To target a specific loaded model, pass `model=<name>`:

```bash
curl -X POST http://localhost:5042/v1/audio/transcriptions \
  -F file=@audio.mp3 \
  -F model=tinyasr
```

An unknown `model` value does **not** error — it falls back to the default model
with a warning in the log. This keeps OpenAI SDK clients (which send
`model=whisper-1`) and the bundled UI working unchanged.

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

### Get async task status

```bash
curl http://localhost:5042/v1/tasks/<task_id>
```

Response when completed:
```json
{"task_id": "abc123...", "status": "completed", "result": {...}}
```

Possible statuses: `pending`, `completed`, `failed`.

### Request with additional parameters

```bash
curl -X POST http://localhost:5042/v1/audio/transcriptions \
  -F file=@audio.mp3 \
  -F model=tinyasr \
  -F language=en \
  -F return_timestamps=true
```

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

- `num_speakers`, `min_speakers`, `max_speakers` (1 to 50) are optional limits on the number of speakers.
- `include[]=emotion` (or `include=emotion`) adds the emotion of each turn. Without it the answer has no
  `emotion` fields.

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

### Turning emotion on

Add this section to `config.json`. It needs an enabled `speakers` section; without `emotion` nothing extra is loaded.

```json
"emotion": { "enabled": true, "device_id": 1 }
```

The GigaAM `emo` weights (484 MB) are downloaded to `~/.cache/gigaam` on the first start if they are not there. When history
is on, it keeps the emotions of the requests that asked for them, for the same `max_history_days`.

## Response format

### Without timestamps

```json
{
  "text": "Transcribed text content",
  "processing_time": 2.34,
  "duration_seconds": 10.5,
  "model": "gigaam"
}
```

### With timestamps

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

## Advanced usage

### Hardware acceleration

The service automatically selects the best available compute device:
- CUDA GPU (device index configured via `device_id` in `config.json`)
- Apple Silicon MPS (for Mac with M1/M2/M3 chips)
- CPU (fallback)

### Transcription history

When `enable_history` is set to `true`, transcription results are saved in a `history` folder organized by date. Each transcription is saved as a JSON file with the format:
```
history/
└── YYYY-MM-DD/
    └── timestamp_filename_xxxx.json
```

## Troubleshooting

### Audio processing issues

If you encounter audio processing errors:
- Ensure that FFmpeg is installed on your system
- Check that the audio file is not corrupted
