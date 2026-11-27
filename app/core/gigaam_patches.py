"""
Изолированные monkey-patches для gigaam.
Каждый патч — функция, которая вызывается явно из GigaAMTranscriber._load_model().
При ошибке патчинга — crash с понятным сообщением (версия gigaam несовместима).
"""

import logging
from subprocess import CalledProcessError

logger = logging.getLogger('app.gigaam_patches')

_load_audio_patched = False


def patch_load_audio():
    """
    Патчит gigaam_preprocess.load_audio: оригинал теряет stderr от ffmpeg при ошибке,
    что делает невозможной диагностику проблем с аудиофайлами.
    """
    global _load_audio_patched
    if _load_audio_patched:
        logger.debug("load_audio уже пропатчен — пропуск")
        return

    import gigaam.preprocess as gigaam_preprocess

    _original_load_audio = gigaam_preprocess.load_audio

    def _load_audio_with_logging(audio_path, sample_rate=gigaam_preprocess.SAMPLE_RATE):
        try:
            return _original_load_audio(audio_path, sample_rate)
        except RuntimeError as e:
            cause = e.__cause__
            if isinstance(cause, CalledProcessError):
                stderr = cause.stderr.decode("utf-8", errors="replace") if cause.stderr else "(пусто)"
                logger.error(
                    "ffmpeg не смог декодировать '%s' (exit code %d). stderr:\n%s",
                    audio_path, cause.returncode, stderr
                )
            raise

    gigaam_preprocess.load_audio = _load_audio_with_logging
    # model/vad_utils импортируют load_audio по имени — подменяем и там.
    import gigaam.model as gigaam_model
    import gigaam.vad_utils as gigaam_vad
    for mod in (gigaam_model, gigaam_vad):
        if hasattr(mod, "load_audio"):
            mod.load_audio = _load_audio_with_logging
    _load_audio_patched = True
    logger.info("load_audio пропатчен для логирования ffmpeg stderr")
