---
name: deploy
description: >
  Use when: user says "deploy", "деплой", "задеплой", "обнови сервер",
  "обнови на orange", "залей на сервер", "перезапусти whisper",
  "рестарт whisper", "статус whisper на orange", "логи whisper на orange".
  Do NOT use for: local development, testing, or unrelated server tasks.
---

# deploy: Деплой STT API на сервер Orange

## Инфраструктура (проверено 2026-12-31)

**Хост:** `orange` (10.10.1.20) -- bare metal, 2× NVIDIA RTX 3090
**Путь на сервере:** `/home/text-generation/servers/whisper-api`
**Рантайм:** Docker Compose, сервис `whisper-api`, контейнер `whisper-api-whisper-api-1`
**Конфиг прода:** `config.orange.json` (задан в `command` файла `docker-compose.yml`)
**Адрес:** `http://10.10.1.20:5042`. Имя `stt.ai.gray` ведёт на прокси; если оно не
отвечает, это ещё не значит, что лежит сервис, -- проверять прямой адрес.

Код примонтирован (`.:/app`): после `git pull` нужен только рестарт. Пересборка нужна при
изменении `requirements*.txt`, `constraints.txt` или `Dockerfile`.

## Доступ

`ssh orange` (пользователь `serge`) хватает на всё: git, docker, логи. Под root git не
запускать: он откажет (dubious ownership) либо оставит в `.git` файлы root.

## Поведенческие правила

- **Деплой = git pull на сервере** -- не копируем файлы через scp.
- **Сначала `git status` на сервере.** Там бывают чужие незакоммиченные правки, и они уже
  работают в проде. Не откатывать, не прятать в stash и не коммитить без решения владельца.
  Если `git pull --ff-only` отказал -- остановиться и показать причину.
- **`config.json` на сервере не трогать.** Прод читает `config.orange.json`; он меняется
  через git, как код.
- **`whisper.service` не запускать и не перезапускать.** Это отключённый systemd-юнит,
  прежний рантайм; в его conda-окружении нет пакетов нынешнего кода.
- **Рестарт отклоняет запросы в очереди** (503) и теряет задачи `/async`; начатые распознавания дорабатывают, но не дольше
  `shutdown_timeout_s`. Модели грузятся ~20-30 сек.
- **После деплоя** -- health И реальная транскрибация, ответ процитировать.

## Процедуры

### 1. Полный деплой (обновление кода + рестарт)

```bash
ssh orange "cd /home/text-generation/servers/whisper-api && git status -sb && git log --oneline -1"
ssh orange "cd /home/text-generation/servers/whisper-api && git pull --ff-only"
ssh orange "cd /home/text-generation/servers/whisper-api && docker compose restart"
sleep 30
curl -s http://10.10.1.20:5042/health
```

Изменения в `docker-compose.yml` рестарт не подхватывает -- нужен `docker compose up -d`.

### 2. Деплой с обновлением зависимостей

Образ собирает сборщик `stt` (контейнер `stt-buildkitd`): в его кэше лежит слой torch, обычный `docker compose --build`
скачал бы его заново. Собирать в чистой копии нужного коммита и под новым тегом, чтобы не затереть работающий образ;
при обрыве загрузки повторить:

```bash
docker buildx build --builder stt --progress=plain --load -t stt-api-server:<дата> .
```

Проверить образ (процедура 8 с этим тегом), затем на сервере:

```bash
cd /home/text-generation/servers/whisper-api && git pull --ff-only
docker tag whisper-api:latest whisper-api:pre-<дата>      # для отката
docker tag stt-api-server:<дата> whisper-api:latest
docker compose up -d --no-build
```

### 3. Только рестарт

```bash
ssh orange "cd /home/text-generation/servers/whisper-api && docker compose restart"
sleep 30
curl -s http://10.10.1.20:5042/health
```

### 4. Статус

```bash
ssh orange "cd /home/text-generation/servers/whisper-api && docker compose ps"
ssh orange "docker stats --no-stream whisper-api-whisper-api-1"
```

### 5. Логи

```bash
ssh orange "docker logs --tail 50 whisper-api-whisper-api-1"
ssh orange "docker logs --since 24h whisper-api-whisper-api-1 2>&1 | grep -E 'ERROR|WARNING'"
```

### 6. Проверка API

```bash
curl -s http://10.10.1.20:5042/health
curl -s http://10.10.1.20:5042/v1/models
curl -s -X POST http://10.10.1.20:5042/v1/audio/transcriptions \
  -F "file=@test.wav" -F "model=gigaam"
```

### 7. Откат

Откатывать коммитом, а не `git checkout <commit>`: detached HEAD ломает следующий `git pull`.

```bash
git revert <commit> && git push origin dev     # локально
```

Затем процедура 1. Если менялся образ, до рестарта вернуть и его: `docker tag whisper-api:pre-<дата> whisper-api:latest`, а
вместо рестарта `docker compose up -d --no-build`.

### 8. Прогон тестов на сервере

Команда и ограничения -- в `.claude/rules/testing.md`. Тесты идут по коду, который лежит на
сервере, а не по локальному рабочему дереву.
