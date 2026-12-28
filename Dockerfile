# TinyASR: только разделяемая библиотека. Веса лежат на хосте, см. config.orange.json.
# WHY: коммит закреплён — API библиотеки ломается между коммитами; сигнатуры ctypes
# в app/core/tinyasr_transcriber.py соответствуют именно ему.
FROM rust:1.100.1-bookworm AS tinyasr
RUN git clone --filter=blob:none --no-checkout https://github.com/dkaraush/tinyasr /src \
    && cd /src && git sparse-checkout set src include \
    && git checkout 39021c5372df3d311c9968583c60331e03ab097b \
    && cargo rustc --release --features c-api --crate-type cdylib

FROM nvidia/cuda:13.0.1-cudnn-runtime-ubuntu24.04

ENV DEBIAN_FRONTEND=noninteractive
ENV PYTHONUNBUFFERED=1
ENV VIRTUAL_ENV=/opt/venv
ENV PATH="$VIRTUAL_ENV/bin:$PATH"

RUN apt-get update && apt-get install -y --no-install-recommends \
    python3.12 python3.12-venv \
    ffmpeg sox libmagic1 \
    git ca-certificates \
    && rm -rf /var/lib/apt/lists/*

RUN python3.12 -m venv $VIRTUAL_ENV

WORKDIR /app

# WHY: constraints.txt закрепляет транзитивные зависимости — без него каждая пересборка
# молча берёт их новые версии. При обновлении пакета менять оба файла.
COPY requirements.txt constraints.txt ./
RUN pip install --no-cache-dir -r requirements.txt -c constraints.txt

COPY --from=tinyasr /src/target/release/libtinyasr.so /usr/local/lib/libtinyasr.so

# Код монтируется через volume — rebuild не нужен при изменениях

EXPOSE 5042

HEALTHCHECK --interval=30s --timeout=5s --start-period=180s --retries=3 CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:5042/health')" || exit 1

CMD ["python", "server.py", "--config", "config.json"]
