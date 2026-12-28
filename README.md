# STT API server

A local, OpenAI-compatible speech recognition API service with pluggable ASR backends (Whisper, GigaAM, TinyASR). This service provides a straightforward way to transcribe audio files in various formats with high accuracy and is designed to be compatible with the OpenAI audio transcription API.

![Client Interface](client.png)

## Features

- 🔊 High-quality speech recognition using Whisper models
- 🌐 OpenAI-compatible API endpoints
- 🚀 Hardware acceleration support (CUDA, MPS)
- ⚡ Flash Attention 2 for faster transcription on compatible GPUs
- 🎛️ Audio preprocessing for better transcription results
- 🔄 Multiple input methods (file upload, URL, base64, local files)
- 📊 Optional timestamp generation for word-level alignment
- 🎧 Convenient built-in client with text editing and audio playback capabilities
- 📱 Responsive web interface included
- 📝 Transcription history logging

## Requirements

- Python 3.12+ recommended
- CUDA-compatible GPU (optional, for faster processing)
- FFmpeg and SoX for audio processing
- Whisper model (download from Hugging Face)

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
    "model_path": "/path/to/whisper/model",
    "language": "russian",
    "enable_history": true,
    "max_history_days": 30,
    "chunk_length_s": 28,
    "batch_size": 6,
    "max_new_tokens": 384,
    "temperature": 0.01,
    "return_timestamps": false,
    "audio_rate": 16000,
    "norm_level": "-0.55",
    "compand_params": "0.3,1 -90,-90,-70,-50,-40,-15,0,0 -7 0 0.15",
    "device_id": 0,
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
| `model_type` | Default model for requests without a `model` parameter |
| `loaded_models` | List of model names to load at startup (the simultaneously-available set). Omit for the legacy single-model behaviour |
| `model_path` | Path to the Whisper model directory (Whisper only; **unused by GigaAM**) |
| `language` | Language for transcription (e.g., "russian", "english") |
| `enable_history` | Whether to save transcription history (true/false) |
| `max_history_days` | Number of days to keep transcription history before rotation |
| `chunk_length_s` | Length of audio chunks for processing (in seconds) |
| `batch_size` | Batch size for processing |
| `max_new_tokens` | Maximum new tokens for the model output |
| `temperature` | Model temperature parameter (lower = more deterministic) |
| `return_timestamps` | Whether to return timestamps in the transcription |
| `audio_rate` | Audio sampling rate in Hz |
| `norm_level` | Normalization level for audio preprocessing |
| `compand_params` | Parameters for audio compression/expansion |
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
  "loaded_models": ["gigaam", "gigaam-multilingual"],
  "models": {
    "gigaam":             { "variant": "v3_e2e_rnnt",        "device_id": 0, "segmentation_model": "/path/to/segmentation" },
    "gigaam-multilingual": { "variant": "multilingual_large_ctc", "device_id": 1, "segmentation_model": "/path/to/segmentation" }
  }
}
```

Notes:

- An old config without `loaded_models` behaves exactly as before — one model.
- `model_type` is always implicitly part of `loaded_models` (prepended if missing)
  and must have a `models.<name>` section (startup fails fast otherwise).
- A `loaded_models` entry without a `models.<name>` section is logged and skipped.
- The **VAD** (pyannote segmentation) used by longform transcription is a single
  shared pipeline. It is initialised by the **first** model in `loaded_models`
  that has a `segmentation_model`, on that model's GPU — so the order of
  `loaded_models` is load-bearing for VAD placement.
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

### Get configuration

```bash
curl http://localhost:5042/config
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
  -F model=gigaam-multilingual
```

An unknown `model` value does **not** error — it falls back to the default model
with a warning in the log. This keeps OpenAI SDK clients (which send
`model=whisper-1`) and the bundled UI working unchanged.

### Transcribe from URL

```bash
curl -X POST http://localhost:5042/v1/audio/transcriptions/url \
  -H "Content-Type: application/json" \
  -d '{"url":"https://example.com/audio.mp3"}'
```

### Transcribe from base64

```bash
curl -X POST http://localhost:5042/v1/audio/transcriptions/base64 \
  -H "Content-Type: application/json" \
  -d '{"file":"base64_encoded_audio_data"}'
```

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
  -F language=english \
  -F return_timestamps=true \
  -F temperature=0.0
```

## Response format

### Without timestamps

```json
{
  "text": "Transcribed text content",
  "processing_time": 2.34,
  "response_size_bytes": 1234,
  "duration_seconds": 10.5,
  "model": "whisper-large-v3"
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
  "response_size_bytes": 2345,
  "duration_seconds": 10.5,
  "model": "whisper-large-v3"
}
```

## Advanced usage

### Using with different models

You can use any Whisper model by changing the `model_path` in the configuration:

1. Download a model from Hugging Face
2. Update the `model_path` in `config.json`
3. Restart the service

The recommended model for Russian speech recognition is [whisper-large-v3-russian-ties-podlodka-v1.2](https://huggingface.co/Apel-sin/whisper-large-v3-russian-ties-podlodka-v1.2).

### Hardware acceleration

The service automatically selects the best available compute device:
- CUDA GPU (device index configured via `device_id` in `config.json`)
- Apple Silicon MPS (for Mac with M1/M2/M3 chips)
- CPU (fallback)

For best performance on NVIDIA GPUs, Flash Attention 2 is used when available.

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
- Ensure that FFmpeg and SoX are installed on your system
- Check that the audio file is not corrupted
- Try different audio preprocessing parameters in the configuration

### Performance issues

For slow transcription:
- Use a GPU if available
- Adjust `chunk_length_s` and `batch_size` parameters
- Consider using a smaller Whisper model
- Reduce `audio_rate` if full quality isn't needed
