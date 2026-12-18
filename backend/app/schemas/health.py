"""Pydantic schemas for health and system status endpoints."""

from pydantic import BaseModel


class StorageStatus(BaseModel):
    data_dir_ready: bool
    models_dir_ready: bool
    reports_dir_ready: bool


class RuntimeStatus(BaseModel):
    python_version: str
    torch_installed: bool
    cuda_available: bool
    device: str


class HealthResponse(BaseModel):
    status: str
    app_name: str
    version: str
    environment: str
    phase: str
    database_connected: bool
    storage: StorageStatus
    runtime: RuntimeStatus
    disclaimer: str
