import json
import logging
import os
from datetime import datetime, timezone
from time import perf_counter, thread_time
from uuid import uuid4

from dotenv import load_dotenv
from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from pydantic import BaseModel, ConfigDict, Field

from intents import predict
from release import check_model, load_model
from train import ROOT

logger = logging.getLogger("uvicorn.error")
MAX_LENGTH = 500


class Message(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)
    text: str = Field(min_length=1, max_length=MAX_LENGTH)


class Prediction(BaseModel):
    intents: list[str]
    version: str
    request_id: str


class Error(BaseModel):
    detail: str
    request_id: str


def create_app():
    load_dotenv(ROOT / ".env")
    model, version = load_model(os.getenv("MODEL_VARIANT", "candidate"))
    logger.info(check_model(model, version))
    app = FastAPI(title="ReelSpotter")

    @app.middleware("http")
    async def log_request(request: Request, call_next):
        start = perf_counter()
        request.state.request_id = uuid4().hex
        try:
            response = await call_next(request)
        except Exception:
            response = JSONResponse(status_code=500, content={
                "detail": "Не удалось обработать запрос.",
                "request_id": request.state.request_id,
            })
        response.headers["X-Request-ID"] = request.state.request_id
        logger.info(json.dumps({
            "time_utc": datetime.now(timezone.utc).isoformat(timespec="milliseconds"),
            "request_id": request.state.request_id,
            "version": version,
            "route": getattr(request.scope.get("route"), "path", None),
            "status": response.status_code,
            "latency_ms": round((perf_counter() - start) * 1000, 2),
            "input_chars": getattr(request.state, "input_chars", None),
            "inference_ms": getattr(request.state, "inference_ms", None),
            "cpu_ms": getattr(request.state, "cpu_ms", None),
            "intents": getattr(request.state, "intents", None),
        }))
        return response

    @app.exception_handler(RequestValidationError)
    async def invalid_message(request: Request, exc: RequestValidationError):
        return JSONResponse(status_code=422, content={
            "detail": f"Пришлите JSON с одним полем text. Длина текста от 1 до {MAX_LENGTH} символов.",
            "request_id": request.state.request_id,
        })

    @app.get("/health")
    def health():
        return {"status": "ok"}

    @app.get("/version")
    def model_version():
        return {"version": version}

    @app.post("/predict", responses={422: {"model": Error}, 500: {"model": Error}})
    def classify(message: Message, request: Request) -> Prediction:
        request.state.input_chars = len(message.text)
        start, cpu = perf_counter(), thread_time()
        try:
            request.state.intents = predict(model, message.text)
        finally:
            request.state.cpu_ms = round((thread_time() - cpu) * 1000, 3)
            request.state.inference_ms = round((perf_counter() - start) * 1000, 3)
        return Prediction(intents=request.state.intents, version=version,
                          request_id=request.state.request_id)

    return app
