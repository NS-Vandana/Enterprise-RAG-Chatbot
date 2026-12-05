import os
import time
import threading
from enum import IntEnum
from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict
from openai import OpenAI


class ClearanceTier(IntEnum):
    PUBLIC = 1
    INTERNAL = 2
    CONFIDENTIAL = 3
    EXECUTIVE = 4


ROLE_CLEARANCE_MAP: dict[str, ClearanceTier] = {
    "guest": ClearanceTier.PUBLIC,
    "analyst": ClearanceTier.INTERNAL,
    "manager": ClearanceTier.CONFIDENTIAL,
    "executive": ClearanceTier.EXECUTIVE,
}


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    nvidia_api_key: str = Field(
        default_factory=lambda: os.getenv("NVIDIA_API_KEY")
        or os.getenv("NVIDIA_NIM_API_KEY", "")
    )
    nvidia_base_url: str = "https://integrate.api.nvidia.com/v1"

    nim_embed_model: str = "nvidia/nemotron-3.5-embed-1b"
    nim_rerank_model: str = "nvidia/nemotron-3.5-rerank-8b"
    nim_fast_llm: str = "nvidia/nemotron-3.5-lightning-30b-a3b"
    nim_reasoning_llm: str = "nvidia/nemotron-3-ultra-550b-a55b"

    qdrant_local_path: str = "./data/qdrant_v2"
    duckdb_path: str = "./data/governance_v2.duckdb"
    qdrant_collection: str = "enterprise_docs_v2"

    nim_max_rpm: int = 35
    embed_dim: int = 1024


class RateLimiter:
    def __init__(self, max_rpm: int = 35):
        self.min_interval = 60.0 / max(1, max_rpm)
        self._lock = threading.Lock()
        self._last_call = 0.0

    def wait(self) -> None:
        with self._lock:
            now = time.monotonic()
            elapsed = now - self._last_call
            if elapsed < self.min_interval:
                time.sleep(self.min_interval - elapsed)
            self._last_call = time.monotonic()


settings = Settings()
nim_limiter = RateLimiter(settings.nim_max_rpm)


def get_nim_client() -> OpenAI:
    if not settings.nvidia_api_key:
        raise RuntimeError(
            "Missing NVIDIA_API_KEY or NVIDIA_NIM_API_KEY in environment/.env"
        )
    return OpenAI(
        base_url=settings.nvidia_base_url,
        api_key=settings.nvidia_api_key,
    )
