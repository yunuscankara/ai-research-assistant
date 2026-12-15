from fastapi import APIRouter, Depends
from starlette.concurrency import run_in_threadpool

from app.api.dependencies import BackendRuntime, get_runtime
from app.api.schemas.documents import HealthResponse
from app.llm import check_ollama_health

router = APIRouter(prefix="/api", tags=["health"])


def _check_vector_db(runtime: BackendRuntime) -> bool:
    try:
        if runtime.collection is None:
            return False
        runtime.collection.count()
        return True
    except Exception:
        return False


@router.get("/health", response_model=HealthResponse)
async def health_check(
    runtime: BackendRuntime = Depends(get_runtime),
) -> HealthResponse:
    """Return service readiness without exposing host paths or environment variables."""
    vector_db_ok = await run_in_threadpool(_check_vector_db, runtime)
    ollama_status = await run_in_threadpool(
        check_ollama_health,
        runtime.config.ollama_url,
        runtime.config.ollama_model,
        3,
    )

    ollama_available = bool(ollama_status.get("reachable"))
    model_available = bool(ollama_status.get("model_available"))
    embedding_loaded = runtime.embedding_model is not None
    reranker_loaded = runtime.reranker_model is not None

    all_ready = (
        vector_db_ok
        and ollama_available
        and model_available
        and embedding_loaded
        and reranker_loaded
    )

    return HealthResponse(
        status="ok" if all_ready else "degraded",
        api_available=True,
        ollama_available=ollama_available,
        model_name=runtime.config.ollama_model,
        model_available=model_available,
        vector_db_available=vector_db_ok,
        embedding_loaded=embedding_loaded,
        reranker_loaded=reranker_loaded,
        reranker_error=(
            "Cross-Encoder reranker model could not be loaded."
            if runtime.reranker_error
            else None
        ),
    )
