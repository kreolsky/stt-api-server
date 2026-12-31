# Backends, engines, speakers — read before editing `app/{backends,speakers}/**` or `app/{config,catalog,engine,transcript}.py`

## The backend contract

`app/backends/base.py` defines `Backend` as a **Protocol**, not a base class: backends conform structurally, they do not
inherit. Reading one backend teaches you that file's habits; the Protocol and its docstrings are the contract.

## Adding a backend

One file, `app/backends/<name>.py`, that publishes its class as `BACKEND`, and an entry with `"backend": "<name>"` in `engines`
of the config. `catalog.py` imports it by name; there is no list to update.

* **Heavy imports only in the constructor.** The config of every engine is checked, disabled ones too, so the module is imported
  on hosts without its libraries, and the tests run without torch.
* Check `settings` with `check_keys` / `check_type` before loading weights, and raise `ConfigError`.
* Return a `Transcript`. Times are seconds rounded to whole milliseconds, through `ms_to_seconds()`. `segments=None` when the
  model makes none; `words` only when asked.
* A model used by `speakers.models` must return `words`: turns are assembled from them.
* Over a native library (`tinyasr.py`): load the `.so` in the constructor, declare `restype`/`argtypes` for every function used, and
  pin the library commit in the `Dockerfile`.

A new family of names also gets an owner in `_MODEL_OWNERS` (`app/api/routes.py`).

## Concurrency

Each `Engine` has one thread and runs jobs one at a time, in order; this is the only limit on parallel model work. Two
engines may share a GPU. A full queue (`max_queue`) gives 503. Waiting jobs can be cancelled, started ones cannot.

The emotion job waits for the other two jobs of its request (`Job.after`) inside its own thread: see the WHY in `Engine._run()`. Never
make those engines wait for emotion, it would deadlock.

## Speakers and emotion

* Diarization runs in a child process because of cuDNN: INVARIANTs in `app/speakers/worker.py` and
  `app/backends/gigaam.py`. Do not move pyannote into the service process, and do not turn cuDNN on there.
* `worker.py` and `assembly.py` must import without torch.
* A failure of speakers or emotion at the start disables only that feature.

## Device placement

`resolve_device()` (`app/backends/device.py`) falls back CUDA -> MPS -> CPU. With CUDA, a `device_id` that has no GPU is an error, never
another GPU: the engine fails to load (see the INVARIANT there). The dev machine takes the MPS path and prod the CUDA one, so a change verified locally has not been
verified on the path that matters. Verify on orange.

## Library patches

Two patches of the `gigaam` library, both in `gigaam.py`: `_patch_load_audio()` replaces `load_audio`, and
`GigaAMBackend._patch_decode()` replaces `_decode` of the model, so that only the requested head is decoded. A mismatch **crashes the
load** on purpose: the installed version is not the one the patch was written for. Never wrap them in a bare `except`.
