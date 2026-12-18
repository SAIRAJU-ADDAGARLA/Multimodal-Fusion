"""Health check endpoint reporting real runtime and storage status."""

import importlib.util
import platform

from fastapi import APIRouter

from app.config import settings
from app.database.connection import check_database_health
from app.schemas.health import HealthResponse, RuntimeStatus, StorageStatus

router = APIRouter(tags=["Health"])


def _detect_runtime() -> RuntimeStatus:
    torch_installed = importlib.util.find_spec("torch") is not None
    cuda_available = False
    device = "cpu"

    if torch_installed:
        import torch

        cuda_available = bool(torch.cuda.is_available())
        device = "cuda" if cuda_available else "cpu"

    return RuntimeStatus(
        python_version=platform.python_version(),
        torch_installed=torch_installed,
        cuda_available=cuda_available,
        device=device,
    )


@router.get("/health", response_model=HealthResponse)
def get_health() -> HealthResponse:
    db_ok = check_database_health()
    storage = StorageStatus(
        data_dir_ready=settings.data_path.is_dir(),
        models_dir_ready=settings.models_path.is_dir(),
        reports_dir_ready=settings.reports_path.is_dir(),
    )
    all_ok = db_ok and storage.data_dir_ready and storage.models_dir_ready and storage.reports_dir_ready

    return HealthResponse(
        status="ok" if all_ok else "degraded",
        app_name=settings.app_name,
        version=settings.app_version,
        environment=settings.environment,
        phase="Phase 1 - Project Setup & Environment Configuration",
        database_connected=db_ok,
        storage=storage,
        runtime=_detect_runtime(),
        disclaimer=(
            "Research prototype only. Outputs are not clinically validated diagnoses "
            "and must not be used for medical decision-making."
        ),
    )
