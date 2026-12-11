#!/bin/sh
# Запуск скрипта прототипа на orange в одноразовом контейнере (боевой не трогаем):
#   ssh orange vocab-bias/code/orange_run.sh <script.py> [аргументы]
# Внутри: /code — скрипты, /audio — записи (ro), /out — результаты, /app — код сервиса (ro).
set -eu
ROOT=$HOME/vocab-bias
IMAGE=$(docker inspect whisper-api-whisper-api-1 --format '{{.Image}}')
free=$(nvidia-smi -i 0 --query-gpu=memory.free --format=csv,noheader,nounits)
[ "$free" -ge 3500 ] || { echo "На GPU0 свободно только ${free} МиБ" >&2; exit 1; }
mkdir -p "$ROOT/out"
exec docker run --rm --gpus device=0 -e HOME=/h -e PYTHONDONTWRITEBYTECODE=1 --user "$(id -u):$(id -g)" \
  -v /home/text-generation/.cache/gigaam:/h/.cache/gigaam:ro \
  -v /home/text-generation/servers/whisper-api:/app:ro \
  -v "$ROOT/code:/code:ro" -v "$ROOT/audio:/audio:ro" -v "$ROOT/out:/out" \
  -w /code "$IMAGE" python "$@"
