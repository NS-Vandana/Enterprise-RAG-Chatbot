from contextlib import asynccontextmanager
from fastapi import FastAPI
from fastapi.responses import RedirectResponse
from app.api.routes import router
from app.storage.schema import init_duckdb, init_qdrant


@asynccontextmanager
async def lifespan(app: FastAPI):
    init_duckdb()
    init_qdrant()
    yield


app = FastAPI(
    title="Verifiable Temporal Enterprise RAG v2.0",
    description="Hybrid RRF + NVIDIA NIM Reranking + Temporal Supersession Diffing + Redacted-Aware RBAC + SHA-256 Claim Receipts",
    version="2.0.0",
    lifespan=lifespan,
)

app.include_router(router, prefix="/api/v2")


@app.get("/healthz")
def healthz():
    return {"status": "ok", "version": "2.0.0"}


@app.get("/", include_in_schema=False)
def root():
    return RedirectResponse(url="/docs")
