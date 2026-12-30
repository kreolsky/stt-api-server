# База — закреплённый образ прода: в нём GigaAM, torch, ffmpeg, Flask и waitress.
FROM gigaam-speakers-base:cfd12085f377

WORKDIR /srv/gigaam-speakers

COPY constraints.txt ./
RUN pip install --no-cache-dir pyannote.audio==4.2.0 -c constraints.txt

COPY *.py ./

EXPOSE 5053

# WHY: унаследованные HEALTHCHECK и CMD указывают на прод: порт 5042 и его server.py.
HEALTHCHECK --interval=30s --timeout=5s --start-period=180s --retries=3 CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:5053/health')" || exit 1

CMD ["python", "server.py"]
