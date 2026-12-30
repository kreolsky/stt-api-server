# TinyASR: только разделяемая библиотека. Веса лежат на хосте, см. config.orange.json.
# WHY: коммит закреплён — API библиотеки ломается между коммитами; сигнатуры ctypes
# в app/backends/tinyasr.py соответствуют именно ему.
FROM rust:1.100.1-bookworm AS tinyasr
RUN git clone --filter=blob:none --no-checkout https://github.com/dkaraush/tinyasr /src \
    && cd /src && git sparse-checkout set src include \
    && git checkout 39021c5372df3d311c9968583c60331e03ab097b \
    && cargo rustc --release --features c-api --crate-type cdylib

# WHY: статическая сборка запускается быстрее пакета Ubuntu — тот загружает больше 200 библиотек.
# Выпуски BtbN за последний день месяца хранятся около двух лет, остальные удаляются через две недели.
FROM rust:1.100.1-bookworm AS ffmpeg
RUN curl -fsSL -o /ffmpeg.tar.xz https://github.com/BtbN/FFmpeg-Builds/releases/download/autobuild-2026-11-30-12-45/ffmpeg-n8.1.3-1018-g945159fc5b-linux64-lgpl-8.1.tar.xz \
    && echo "254dbd9798cfd2248168239121a3385f06c6d41919051ebe11a5317c2ac2af5e  /ffmpeg.tar.xz" | sha256sum -c \
    && mkdir /ffmpeg && tar -xJf /ffmpeg.tar.xz -C /ffmpeg --strip-components=1

FROM nvidia/cuda:13.0.1-cudnn-runtime-ubuntu24.04

ENV DEBIAN_FRONTEND=noninteractive
ENV PYTHONUNBUFFERED=1
ENV VIRTUAL_ENV=/opt/venv
ENV PATH="$VIRTUAL_ENV/bin:$PATH"

RUN apt-get update && apt-get install -y --no-install-recommends \
    python3.12 python3.12-venv \
    git ca-certificates \
    && rm -rf /var/lib/apt/lists/*

RUN python3.12 -m venv $VIRTUAL_ENV

WORKDIR /app

# WHY: torch с библиотеками CUDA — несколько гигабайт. В своём слое он не качается заново, когда меняются
# остальные пакеты. Версии его мелких зависимостей приводит к constraints.txt следующая установка.
COPY requirements-torch.txt ./
RUN pip install --no-cache-dir -r requirements-torch.txt

# WHY: constraints.txt закрепляет транзитивные зависимости — без него каждая пересборка
# молча берёт их новые версии. При обновлении пакета менять оба файла.
COPY requirements.txt constraints.txt ./
# WHY: этот кэш pip остаётся на хосте сборки, в образ не попадает. Для torch не годится: BuildKit
# удаляет кэши больше 1,3 ГБ, которые не использовались двое суток.
# WHY: sed убирает torch — пакеты по прямой ссылке pip скачивает заново, даже если они уже установлены.
RUN --mount=type=cache,target=/root/.cache/pip sed -i '/^-r requirements-torch.txt$/d' requirements.txt \
    && pip install -r requirements.txt -c constraints.txt

COPY --from=tinyasr /src/target/release/libtinyasr.so /usr/local/lib/libtinyasr.so
COPY --from=ffmpeg /ffmpeg/bin/ffmpeg /usr/local/bin/ffmpeg

# Код монтируется через volume — rebuild не нужен при изменениях

EXPOSE 5042

HEALTHCHECK --interval=30s --timeout=5s --start-period=180s --retries=3 CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:5042/health')" || exit 1

CMD ["python", "server.py", "--config", "config.json"]
