from contextlib import asynccontextmanager
from typing import Callable

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.api.dependencies import BackendRuntime
from app.api.routes.chat import router as chat_router
from app.api.routes.documents import router as documents_router
from app.api.routes.health import router as health_router
from app.config import DEFAULT_CONFIG, AppConfig


def create_app(
    config: AppConfig | None = None,
    *,
    collection=None,
    embedding_model=None,
    reranker_model=None,
    load_models: bool = True,
    answer_fn: Callable | None = None,
    summary_llm_fn: Callable | None = None,
) -> FastAPI:
    """Build the FastAPI application reusing the singleton RAG runtime across requests."""
    resolved_config = config or DEFAULT_CONFIG
    runtime = BackendRuntime(
        config=resolved_config,
        collection=collection,
        embedding_model=embedding_model,
        reranker_model=reranker_model,
        answer_fn=answer_fn,
        summary_llm_fn=summary_llm_fn,
    )

    @asynccontextmanager
    async def lifespan(app_instance: FastAPI):
        runtime.startup(load_models=load_models)
        app_instance.state.runtime = runtime
        yield

    application = FastAPI(
        title="AI Study Assistant API",
        description="Local-first RAG API over uploaded PDF documents.",
        version="0.1.0",
        lifespan=lifespan,
    )
    application.state.runtime = runtime

    application.add_middleware(
        CORSMiddleware,
        allow_origins=list(resolved_config.cors_origins),
        allow_credentials=False,
        allow_methods=["GET", "POST", "DELETE", "OPTIONS"],
        allow_headers=["Content-Type"],
    )

    application.include_router(health_router)
    application.include_router(documents_router)
    application.include_router(chat_router)

    return application


app = create_app()
