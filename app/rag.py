"""RAG Q&A pipeline combining retrieval, versioned prompts, and an LLM client."""

from __future__ import annotations

import inspect
import json
import re
import time
from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field, ValidationError

from app.config import EvalConfig
from app.llm import LLMClient
from app.vector_store import RetrievedChunk, VectorStore

DEFAULT_PROMPTS_DIR = Path(__file__).parent / "prompts"


class RAGAnswer(BaseModel):
    """Structured JSON answer returned by the RAG prompt."""

    answer: str
    refused: bool
    cited_section_ids: list[str] = Field(default_factory=list)


class RAGResult(BaseModel):
    """Structured output of a single RAG Q&A invocation."""

    query: str
    answer: str
    refused: bool = False
    cited_section_ids: list[str] = Field(default_factory=list)
    schema_valid: bool = True
    schema_error: str | None = None
    raw_output: str = ""
    retrieved_chunks: list[RetrievedChunk]
    config_hash: str
    latency_ms: float
    retry_count: int = 0
    backoff_wait_ms: float = 0.0
    input_tokens: int = 0
    output_tokens: int = 0


def parse_rag_answer(raw_text: str) -> tuple[RAGAnswer, bool, str | None]:
    """Parse raw LLM text as RAGAnswer JSON; return (parsed, schema_valid, error)."""
    cleaned = raw_text.strip()
    fence_match = re.match(r"^```(?:json)?\s*(.*?)\s*```$", cleaned, re.DOTALL)
    if fence_match:
        cleaned = fence_match.group(1).strip()
    try:
        parsed = RAGAnswer.model_validate_json(cleaned)
        return parsed, True, None
    except (ValidationError, json.JSONDecodeError) as exc:
        return (
            RAGAnswer(answer=raw_text.strip(), refused=False, cited_section_ids=[]),
            False,
            str(exc),
        )


def load_prompt_template(version: str, prompts_dir: Path = DEFAULT_PROMPTS_DIR) -> str:
    """Load a versioned prompt template from disk."""
    prompt_path = prompts_dir / f"{version}.txt"
    if not prompt_path.exists():
        raise FileNotFoundError(f"Prompt template not found: {prompt_path}")
    return prompt_path.read_text(encoding="utf-8")


class RAGPipeline:
    """Minimal, reproducible RAG Q&A pipeline."""

    def __init__(
        self,
        config: EvalConfig,
        vector_store: VectorStore,
        llm_client: LLMClient,
        prompts_dir: Path = DEFAULT_PROMPTS_DIR,
    ) -> None:
        self.config = config
        self.vector_store = vector_store
        self.llm_client = llm_client
        self.prompt_template = load_prompt_template(config.prompt_version, prompts_dir)

    def answer(self, query: str) -> RAGResult:
        """Retrieve context, render the versioned prompt, and query the LLM."""
        start = time.perf_counter()
        retrieved = self.vector_store.search(query, k=self.config.retriever_k)
        context_parts: list[str] = []
        for item in retrieved:
            sids = item.chunk.section_ids or [item.chunk.chunk_id]
            for sid in sids:
                context_parts.append(f"[{sid}]\n{item.chunk.text}")
        context_block = "\n\n".join(context_parts)
        prompt = self.prompt_template.format(context=context_block, query=query)
        gen_kwargs: dict[str, Any] = {
            "prompt": prompt,
            "temperature": self.config.temperature,
        }
        sig = inspect.signature(self.llm_client.generate)
        if "seed" in sig.parameters or any(
            p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values()
        ):
            gen_kwargs["seed"] = self.config.seed
        response = self.llm_client.generate(**gen_kwargs)
        elapsed_ms = (time.perf_counter() - start) * 1000.0
        parsed, schema_valid, schema_error = parse_rag_answer(response.content)
        return RAGResult(
            query=query,
            answer=parsed.answer,
            refused=parsed.refused,
            cited_section_ids=parsed.cited_section_ids,
            schema_valid=schema_valid,
            schema_error=schema_error,
            raw_output=response.content,
            retrieved_chunks=retrieved,
            config_hash=self.config.config_hash,
            latency_ms=round(elapsed_ms, 2),
            retry_count=response.retry_count,
            backoff_wait_ms=response.backoff_wait_ms,
            input_tokens=response.input_tokens,
            output_tokens=response.output_tokens,
        )
