"""FastAPI application entry point for Multimodal Histopathology AI."""

import logging
from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.api.analysis import router as analysis_router
from app.api.health import router as health_router
from app.config import settings
from app.database.connection import Base, engine
import app.models  # noqa: F401 - register ORM models before create_all

logging.basicConfig(
    level=logging.DEBUG if settings.debug else logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger("histopathology_ai")


def _ensure_storage_directories() -> None:
    for path in (
        settings.data_path / "raw",
        settings.data_path / "processed",
        settings.data_path / "patches",
        settings.models_path,
        settings.reports_path,
    ):
        path.mkdir(parents=True, exist_ok=True)


@asynccontextmanager
async def lifespan(app: FastAPI):
    logger.info("Starting %s v%s (%s)", settings.app_name, settings.app_version, settings.environment)
    _ensure_storage_directories()
    Base.metadata.create_all(bind=engine)
    yield
    logger.info("Shutting down %s", settings.app_name)


app = FastAPI(
    title=settings.app_name,
    version=settings.app_version,
    description=(
        "Backend API for Multimodal Fusion of H&E and IHC Histopathology Images "
        "for Enhanced Cancer Grading and Biomarker Prediction (Research Prototype)."
    ),
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.cors_origin_list,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(health_router, prefix="/api")
app.include_router(analysis_router, prefix="/api")


@app.get("/", tags=["Root"])
def read_root() -> dict[str, str]:
    return {
        "message": "Multimodal Histopathology AI API is running.",
        "docs": "/docs",
        "health": "/api/health",
    }
