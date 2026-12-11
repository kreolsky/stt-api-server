#!/bin/sh
# Точка отсчёта с живого сервиса: каждая запись × модель × 2 прогона, последовательно.
# Использование: baseline_service.sh <папка с аудио> <папка результатов> [url]
set -eu
AUDIO=$1; OUT=$2; URL=${3:-http://localhost:5042}
mkdir -p "$OUT"
for run in 1 2; do for model in gigaam gigaam-raw; do
  find "$AUDIO" -type f \( -name '*.m4a' -o -name '*.webm' \) | sort | while read -r f; do
    id=$(basename "${f%.*}")
    curl -sS --max-time 320 -F "file=@$f" -F "model=$model" \
      "$URL/v1/audio/transcriptions" -o "$OUT/$id.$model.run$run.json" -w "$id $model run$run %{http_code} %{time_total}s\n"
  done
done; done
