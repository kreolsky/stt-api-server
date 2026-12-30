"""Маршруты API."""

import asyncio
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Annotated, Any

from fastapi import APIRouter, Depends, File, Form, Request, UploadFile
from fastapi.responses import FileResponse, JSONResponse, PlainTextResponse, Response
from starlette.datastructures import FormData

from ..catalog import Catalog
from ..config import ServiceConfig
from ..history import save_history
from ..pipeline import Pipeline, Submission
from ..tasks import Result, TaskStore
from ..transcript import Transcript
from .errors import TaskNotFoundError
from .formats import Granularity, OutputOptions, ResponseFormat, render
from .speakers import read_emotion, read_speaker_counts, refuse_diarized

_INDEX = Path(__file__).parent.parent / "static" / "index.html"

# Семейство модели (имя до первого дефиса) → владелец для /v1/models.
_MODEL_OWNERS = {"gigaam": "ai-sage", "tinyasr": "TelegramMessenger"}


@dataclass(frozen=True)
class TranscriptionForm:
    """Проверенные поля формы запроса; raw — все поля, для параметров из speakers.py."""

    file: UploadFile
    model: str | None
    language: str | None
    output: OutputOptions
    raw: FormData


async def _read_form(
    request: Request,
    file: Annotated[UploadFile, File()],
    model: Annotated[str | None, Form()] = None,
    language: Annotated[str | None, Form()] = None,
    response_format: Annotated[ResponseFormat, Form()] = "json",
    return_timestamps: Annotated[bool, Form()] = False,
    granularities: Annotated[list[Granularity] | None, Form(alias="timestamp_granularities[]")] = None,
    # WHY: на эти модели температура не влияет, но неверное значение — ошибка клиента.
    temperature: Annotated[float | None, Form(allow_inf_nan=False)] = None,
) -> TranscriptionForm:
    output = OutputOptions(response_format, return_timestamps, frozenset(granularities or ()))
    # WHY: параметры говорящих не объявлены здесь: FastAPI отклонил бы неверные и для обычной модели.
    return TranscriptionForm(file, model, language, output, await request.form())


FormFields = Annotated[TranscriptionForm, Depends(_read_form)]


def create_router(config: ServiceConfig, catalog: Catalog, pipeline: Pipeline, tasks: TaskStore) -> APIRouter:
    """Все маршруты сервиса."""
    router = APIRouter()

    async def submit(form: TranscriptionForm) -> Submission:
        model = catalog.resolve(form.model)
        emotion = read_emotion(form.raw, form.output, model)
        counts: dict[str, int] = {}
        if model.diarization is None:
            refuse_diarized(form.output)
        else:
            counts = read_speaker_counts(form.raw, form.output)
        submission = await pipeline.submit(
            form.file.file, model, form.language, form.output.needs_words, counts, emotion
        )
        # WHY: иначе загруженный файл занимал бы диск, пока запрос ждёт в очереди.
        await form.file.close()
        return submission

    async def finish(submission: Submission, transcript: Transcript, form: TranscriptionForm) -> Result:
        """Готовит тело ответа и сохраняет историю."""
        info = {
            "processing_time": time.monotonic() - submission.started_at,
            "duration_seconds": submission.duration,
            "model": submission.model.name,
        }
        body = render(transcript, form.output, info)
        record = {"text": transcript.text, **info, **(body if isinstance(body, dict) else {})}
        if transcript.utterances is not None:
            # INVARIANT: в истории модели с говорящими всегда есть сегменты с метками, при любом формате ответа.
            # Why: в json и text говорящие есть только внутри текста, разобрать его потом нельзя.
            record = render(transcript, OutputOptions("diarized_json"), info)
        await asyncio.to_thread(save_history, record, form.file.filename or "audio", config)
        return body

    @router.get("/")
    async def index() -> FileResponse:
        """HTML-клиент."""
        return FileResponse(_INDEX)

    @router.get("/health")
    async def health() -> dict[str, Any]:
        return {
            "status": "ok",
            "version": config.version,
            "model": catalog.default_model,
            "models": list(catalog.models),
            "failed_engines": list(catalog.failed),
            "engines": {
                name: {"queue_length": engine.queue_length, "running_seconds": engine.running_seconds}
                for name, engine in catalog.engines.items()
            },
        }

    @router.get("/v1/models")
    async def list_models() -> dict[str, Any]:
        return {"data": [_model_info(name) for name in catalog.models], "object": "list"}

    @router.get("/v1/models/{model_id}")
    async def retrieve_model(model_id: str) -> dict[str, Any]:
        if model_id not in catalog.models:
            raise catalog.not_found(model_id)
        return _model_info(model_id)

    @router.post("/v1/audio/transcriptions")
    async def transcribe(form: FormFields) -> Response:
        submission = await submit(form)
        body = await finish(submission, await pipeline.wait(submission), form)
        return PlainTextResponse(body) if isinstance(body, str) else JSONResponse(body)

    @router.post("/v1/audio/transcriptions/async")
    async def transcribe_async(form: FormFields) -> JSONResponse:
        submission = await submit(form)

        async def outcome() -> Result:
            return await finish(submission, await pipeline.result(submission), form)

        return JSONResponse({"task_id": tasks.start(submission.jobs, outcome())}, 202)

    @router.get("/v1/tasks/{task_id}")
    async def task_status(task_id: str) -> dict[str, Any]:
        task = tasks.get(task_id)
        if task is None:
            raise TaskNotFoundError("Task not found")
        response: dict[str, Any] = {"task_id": task_id, "status": task.status}
        if task.status == "completed":
            response["result"] = task.result
        elif task.status == "failed":
            response["error"] = task.error
        return response

    return router


def _model_info(model_id: str) -> dict[str, Any]:
    return {
        "id": model_id,
        "object": "model",
        "owned_by": _MODEL_OWNERS.get(model_id.split("-")[0], "openai"),
        "permissions": [],
    }
