# Backlog

One line per out-of-scope finding or deferred check, newest at the bottom: `- YYYY-MM-DD · <review|audit|plan|drive|session> · <user scenario or concrete defect> · <file:line or system> · <S|M|L|?>`.
A taken item is DELETED in the first commit of the work that takes it — git is the history. Triage: `/backlog`.

- 2026-12-24 · session · Return no earlier than 2026-12-25 14:00 UTC (a day of normal traffic): check that host memory no longer leaks with cuDNN off. The A/B test confirmed cuDNN as the main cause, but long files (30-120 s) still grew by 1.3-1.6 MiB per file with it off, and 100 files could not tell warm-up from a slow leak. Measure: `ssh root@orange 'C=whisper-api-whisper-api-1; docker inspect -f "{{.State.StartedAt}}" $C; grep VmRSS /proc/$(docker inspect -f "{{.State.Pid}}" $C)/status'`. Baseline: 5605740 kB, container started 2026-12-24 13:59 UTC; a later start time resets the baseline. Close if growth is a few hundred MB and levels off on a second reading; about 2 GB a day means another source, reopen the investigation starting with `transcribe_longform` · app/core/gigaam_transcriber.py (`_load_model`, INVARIANT on cuDNN) · S
