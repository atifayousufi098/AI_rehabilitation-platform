import os
import sys
import time
from contextlib import asynccontextmanager
from typing import Any, Dict

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse, JSONResponse
from starlette.staticfiles import StaticFiles

# Ensure imports work when running `python services/main.py` from the repo root.
ROOT_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

from services.core.config import settings
from services.core.database import Base, engine

# ── Route imports ──────────────────────────────────────────────────────────────
from services.routes import auth
from services.routes import ai as ai_routes
from services.routes import patients as patient_routes
from services.routes import realtime as realtime_routes
from services.routes import sensor as sensor_routes
from services.routes import sessions as session_routes
from services.routes import rehab_exercises as rehab_exercises_routes
from services.routes import predict as predict_routes
from services.routes import management as management_routes
from services.routes import history as history_routes
from services.sensor.stream.sensor_stream_api import router as sensor_stream_router
from services.routes import reports as reports_routes
import asyncio

# ── App startup ────────────────────────────────────────────────────────────────

_START_TIME = time.time()
_REQUEST_COUNT: Dict[str, int] = {"total": 0, "errors": 0}


@asynccontextmanager
async def lifespan(app: FastAPI):
    try:
        Base.metadata.create_all(bind=engine)
    except Exception as e:
        print(f"[startup] Warning: could not create DB tables yet: {e}")

    # If AI model checkpoint is missing, kick off a lightweight background training job.
    try:
        checkpoint_path = settings.MODEL_CHECKPOINT
        if not os.path.exists(checkpoint_path):

            async def _bg_train():
                try:
                    print(
                        "[startup] No model checkpoint found. Starting lightweight background training..."
                    )
                    from services.ai.training.train import TrainConfig, train_model

                    processed_dir = os.path.abspath(
                        os.path.join(
                            os.path.dirname(__file__),
                            "..",
                            "..",
                            "datasets",
                            "processed",
                        )
                    )
                    cfg = TrainConfig(
                        epochs=3,
                        batch_size=8,
                        processed_dir=processed_dir,
                        checkpoint_path=checkpoint_path,
                    )
                    loop = asyncio.get_event_loop()
                    await loop.run_in_executor(None, lambda: train_model(cfg))
                    print(
                        "[startup] Background training finished (checkpoint saved if successful)."
                    )
                except Exception as e:
                    print(f"[startup] Background training error: {e}")

            asyncio.create_task(_bg_train())
    except Exception:
        pass
    yield


app = FastAPI(
    title=settings.PROJECT_NAME,
    version=settings.PROJECT_VERSION,
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.CORS_ORIGINS,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ── Middleware: request counter ────────────────────────────────────────────────


@app.middleware("http")
async def count_requests(request, call_next):
    _REQUEST_COUNT["total"] += 1
    try:
        response = await call_next(request)
        if response.status_code >= 500:
            _REQUEST_COUNT["errors"] += 1
        return response
    except Exception:
        _REQUEST_COUNT["errors"] += 1
        raise


# ── Auth & core routes ─────────────────────────────────────────────────────────

app.include_router(auth.router, prefix="/auth", tags=["auth"])
app.include_router(ai_routes.router, prefix="/ai", tags=["ai"])
app.include_router(predict_routes.router, prefix="", tags=["ai"])
app.include_router(session_routes.router, prefix="", tags=["session"])
app.include_router(patient_routes.router, prefix="", tags=["patients"])
app.include_router(sensor_routes.router, prefix="", tags=["sensor"])
app.include_router(rehab_exercises_routes.router)

# ── Management CRUD ────────────────────────────────────────────────────────────

app.include_router(management_routes.router)

# ── WebSocket routes ───────────────────────────────────────────────────────────

app.include_router(realtime_routes.router, tags=["realtime"])
app.include_router(sensor_stream_router, tags=["sensor-stream"])
from services.routes import comments as comments_routes

# ── Root & UI ──────────────────────────────────────────────────────────────────


@app.get("/api")
def root() -> Dict[str, Any]:
    return {
        "status": "ok",
        "service": settings.PROJECT_NAME,
        "version": settings.PROJECT_VERSION,
    }


@app.get("/", response_class=HTMLResponse, include_in_schema=False)
@app.get("/ui", response_class=HTMLResponse, include_in_schema=False)
def ui() -> str:
    ui_file = os.path.join(ROOT_DIR, "index.html")
    if os.path.exists(ui_file):
        with open(ui_file, encoding="utf-8") as f:
            return f.read()
    return "<h1>UI not found — place index.html at repo root</h1>"


# Mount static assets (place files in services/static/ to serve under /static)
static_path = os.path.join(os.path.dirname(__file__), "static")
if os.path.exists(static_path):
    app.mount("/static", StaticFiles(directory=static_path), name="static")

# Comments router (simple in-memory comments for movements)
app.include_router(comments_routes.router)
app.include_router(reports_routes.router)
app.include_router(history_routes.router)


# ── Health check ───────────────────────────────────────────────────────────────


@app.get("/health", tags=["ops"])
def health() -> Dict[str, Any]:
    db_ok = _check_db()
    status = "healthy" if db_ok else "degraded"
    return {
        "status": status,
        "uptime_seconds": round(time.time() - _START_TIME, 1),
        "db": "ok" if db_ok else "error",
        "version": settings.PROJECT_VERSION,
    }


def _check_db() -> bool:
    try:
        from sqlalchemy import text

        with engine.connect() as conn:
            conn.execute(text("SELECT 1"))
        return True
    except Exception:
        return False


# ── Metrics (Prometheus-compatible text format) ────────────────────────────────


@app.get("/metrics", tags=["ops"], include_in_schema=False)
def metrics():
    uptime = round(time.time() - _START_TIME, 1)
    lines = [
        "# HELP rehab_requests_total Total HTTP requests handled",
        "# TYPE rehab_requests_total counter",
        f"rehab_requests_total {_REQUEST_COUNT['total']}",
        "# HELP rehab_errors_total Total HTTP 5xx errors",
        "# TYPE rehab_errors_total counter",
        f"rehab_errors_total {_REQUEST_COUNT['errors']}",
        "# HELP rehab_uptime_seconds Seconds since process start",
        "# TYPE rehab_uptime_seconds gauge",
        f"rehab_uptime_seconds {uptime}",
    ]
    # Try prometheus_client if installed for richer metrics
    try:
        from prometheus_client import CONTENT_TYPE_LATEST, generate_latest  # type: ignore
        from starlette.responses import Response

        return Response(generate_latest(), media_type=CONTENT_TYPE_LATEST)
    except ImportError:
        pass
    return JSONResponse(
        content={
            "requests_total": _REQUEST_COUNT["total"],
            "errors_total": _REQUEST_COUNT["errors"],
            "uptime_seconds": uptime,
        }
    )
