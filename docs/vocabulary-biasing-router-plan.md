# Router plan: expose `stt/gigaam/uzi`

**Date:** 2026-12-11 · **Status:** blocked on the preconditions below
**For:** a separate session in `llm-api-gateway`. Background: `vocabulary-biasing-start-note.md`.

## Goal

Clients reach the ultrasound-vocabulary model through the router as `stt/gigaam/uzi`.
No router code changes: one config entry per router.

## Preconditions — do not start until all hold

1. The reference transcripts are scored and the vocabulary passes the threshold in the start note.
2. The STT server serves `gigaam-uzi` on orange. Check it directly, bypassing the router:

   ```bash
   ssh orange 'curl -sS -F "file=@$HOME/vocab-bias/audio/2-control/395601.m4a" -F model=gigaam-uzi \
     http://localhost:5042/v1/audio/transcriptions' | jq -r .model
   ```

   Must print `gigaam-uzi`. On 2026-12-11 it prints `gigaam`: the server answers 200 for an
   unknown model and silently uses the default. **The `model` field is the only visible sign.**

## Facts (checked 2026-12-11)

- Two routers run on `ssh docker`: main `/home/serge/docker/server-ai-api` (port 8777) and ext
  `/home/serge/docker/server-ai-api-ext` (port 8778). Ext is chained behind main.
- Their `config/` is authoritative and edited on the host; it is never pushed from the repo.
  The repo's `config/models.yaml` only has `stt/dummy` and needs no edit.
- Config hot-reloads (every 5 s by default). An invalid config keeps the old one live.
- Main has `stt/gigaam`, `stt/gigaam/big`, `stt/gigaam/raw`, `stt/gigaam/big/raw`.
  Ext has only `stt/gigaam` and `stt/gigaam/big`. All are `is_hidden: true`.

## Decisions to confirm with the user

- **Ext too?** Default: main only, unless a client of ext needs the vocabulary.
- **Which keys?** A key with a non-empty `allowed_models` gets 403 until `stt/gigaam/uzi` is added to it.
  `user_keys.yaml` on the host was not inspected.

## Order

1. Back up on the host, in each router being edited, outside `config/`:
   `cp config/models.yaml models.yaml.bak-uzi`.
2. Main, `config/models.yaml`, next to the other `stt/` entries:

   ```yaml
     stt/gigaam/uzi:
       provider: transcriber
       provider_model_name: gigaam-uzi
       is_hidden: true
   ```

3. Grant the model to the chosen restricted keys in `config/user_keys.yaml`.
4. Wait for the reload, check the log for a veto, run the validation below against port 8777.
5. If ext is included, only after main passes:

   ```yaml
     stt/gigaam/uzi:
       provider: main
       provider_model_name: stt/gigaam/uzi
       is_hidden: true
   ```

   The key ext uses for main must also be allowed this model. Validate on port 8778.

**Rollback:** restore the backup; hot reload applies it.

## Validation

Do not look for the model in `/v1/models`: hidden models are not listed.

```bash
curl -sS -H "Authorization: Bearer $KEY" -F "file=@402256.m4a" -F model=stt/gigaam/uzi \
  http://<docker host>:8777/v1/audio/transcriptions | tee uzi.json | jq -r .model
```

1. `.model` is `gigaam-uzi`. `gigaam` means the STT server fell back: stop and fix it there.
2. `.text` is byte-identical to the same file sent directly to orange with `model=gigaam-uzi`.
3. `.text` differs from `stt/gigaam` on 402256. Identical text means the vocabulary is not active.
4. `stt/gigaam` still returns what it returned before the edit.
5. A key without the grant gets 403.

Quote the real output in the report.

## Not doing

- Changing the default STT model; clients opt in by name.
- Timestamps. The router turns `return_timestamps` into `response_format=verbose_json`, which the
  STT server ignores, so no segments come through the router for any model today.
- Main's `.env` sets `DEFAULT_STT_MODEL="stt/dummy"`, absent from its `models.yaml`, so a request
  without `model` likely fails. Not tested; raise it with the user separately.
