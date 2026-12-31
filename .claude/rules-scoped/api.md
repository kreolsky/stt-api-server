# API layer — read before editing `app/api/**` or `app/{main,pipeline,tasks,history,log}.py`

## Route rules

* New endpoints go inside `create_router()` in `app/api/routes.py`.
* **Every** transcription goes through `Pipeline.submit()`, then `wait()` (sync) or `result()` (async). A route never calls a
  backend or an engine directly: it reads the form, resolves the model and renders the answer.
* Parameters that only make sense for models with speakers are checked in `app/api/speakers.py`, not declared in the form:
  FastAPI would refuse a wrong value for ordinary models too.
* A new response format = a value in `ResponseFormat` and a function in `_RENDERERS` (`app/api/formats.py`).

Current surface: `/`, `/static/*` (web client), `/health`, `/v1/models`, `/v1/models/{model_id}`, `/v1/audio/transcriptions` (+ `/async`),
`/v1/tasks/{task_id}`.

## OpenAI compatibility is a contract, not a nicety

`/v1/audio/transcriptions` exists so OpenAI SDK clients work unmodified. That constrains changes:

* **Response shape is fixed.** Adding a field is safe; renaming or removing one breaks clients silently. The router
  (`server-ai-api`) and `video-tools` are consumers too: see the INVARIANT in `_verbose_json` and the WHY in `_json`.
* **An unknown `model` is a 404**, see the INVARIANT in `Catalog.resolve()`. Stock clients that send `whisper-1` work through
  `aliases` in the config; do not remove that alias.
* **Every error has the OpenAI shape.** A new exception gets a row in `_KNOWN` (`app/api/errors.py`); its text goes to the
  client. Anything not listed becomes a 500 without details.
* Test with a real OpenAI SDK client, not only curl — the SDK's multipart encoding differs
  from a hand-written `-F` (see "verify with a different tool" in `testing.md`).

## Lifetime of a request

* The request's folder is removed by the end of its last accepted job, not by the client leaving: INVARIANT in `Pipeline.submit()`.
* On timeout (504) or a lost client the waiting jobs are cancelled, but a job that has started runs to the end and keeps its
  engine busy. Do not add retries on top of that without thinking about the queue.
* Shutdown starts at the signal, not in the lifespan: INVARIANT in `server.py`. `stop_grace_period` in `docker-compose.yml` must
  stay above `shutdown_timeout_s`.

## Async transcription

`/v1/audio/transcriptions/async` answers 202 with a task id; state lives in `TaskStore`, in memory, and a finished task is kept
for an hour. It does not survive a restart, so a deploy loses unfinished work. Do not build
long-lived client contracts on top of it without saying so explicitly.
