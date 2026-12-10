"""Typed YAML configuration and deterministic config/run hashing."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field

DEFAULT_CORPUS_DIR = Path(__file__).parent / "data" / "fastapi_docs"


def compute_corpus_sha256(docs_dir: Path | None = None) -> str:
    """Return a deterministic SHA-256 hex digest over LF-normalized resolved corpus markdown."""
    target_dir = docs_dir if docs_dir is not None else DEFAULT_CORPUS_DIR
    if not target_dir.exists():
        return ""
    h = hashlib.sha256()
    for md_path in sorted(target_dir.rglob("*.md")):
        rel = md_path.relative_to(target_dir).as_posix()
        h.update(rel.encode("utf-8"))
        h.update(b"\n")
        h.update(md_path.read_bytes().replace(b"\r\n", b"\n"))
        h.update(b"\n")
    return h.hexdigest()


class EvalConfig(BaseModel):
    """Immutable run configuration identified by a deterministic SHA-256 hash."""

    model_config = ConfigDict(frozen=True)

    provider: Literal[
        "openai",
        "anthropic",
        "ollama",
        "groq",
        "openrouter",
        "nvidia",
        "gemini",
    ] = "openai"
    model: str = Field(min_length=1)
    base_url: str | None = None
    api_key_env: str | None = None
    prompt_version: str = Field(default="v1", min_length=1)
    retriever_k: int = Field(default=3, ge=1, le=50)
    chunk_size: int = Field(default=400, ge=50, le=8000)
    chunk_overlap: int = Field(default=50, ge=0)
    chunking_strategy: Literal["fixed", "semantic"] = "fixed"
    embedding_provider: str = "hash"
    embedding_model: str = "hash-256"
    temperature: float = Field(default=0.0, ge=0.0, le=2.0)
    seed: int = Field(default=42)
    docs_commit: str = Field(
        default="0124309edd2a59c8413716739e267c4f4e6e2d14",
        min_length=7,
    )

    @property
    def config_hash(self) -> str:
        """Return a deterministic 12-char SHA-256 digest of config, prompt, and corpus."""
        prompt_path = Path(__file__).parent / "prompts" / f"{self.prompt_version}.txt"
        prompt_sha = (
            hashlib.sha256(prompt_path.read_bytes().replace(b"\r\n", b"\n")).hexdigest()
            if prompt_path.exists()
            else ""
        )
        payload = {
            "config": self.model_dump(),
            "prompt_sha256": prompt_sha,
            "corpus_sha256": compute_corpus_sha256(),
        }
        canonical = json.dumps(payload, sort_keys=True, separators=(",", ":"))
        return hashlib.sha256(canonical.encode("utf-8")).hexdigest()[:12]

    def run_hash(
        self,
        prompt_bytes: bytes,
        dataset_bytes: bytes,
        corpus_sha256: str | None = None,
    ) -> str:
        """Return a deterministic 12-char hash binding config, prompt, corpus, and dataset."""
        payload = {
            "config": self.model_dump(),
            "prompt_sha256": hashlib.sha256(prompt_bytes).hexdigest(),
            "dataset_sha256": hashlib.sha256(dataset_bytes).hexdigest(),
            "corpus_sha256": (
                corpus_sha256 if corpus_sha256 is not None else compute_corpus_sha256()
            ),
        }
        canonical = json.dumps(payload, sort_keys=True, separators=(",", ":"))
        return hashlib.sha256(canonical.encode("utf-8")).hexdigest()[:12]


def load_config(path: Path) -> EvalConfig:
    """Load and validate an EvalConfig from a YAML file."""
    raw_text = path.read_text(encoding="utf-8")
    data = yaml.safe_load(raw_text)
    if not isinstance(data, dict):
        raise ValueError(f"Expected a YAML mapping in {path}, got {type(data).__name__}")
    config = EvalConfig.model_validate(data)
    if config.chunk_overlap >= config.chunk_size:
        raise ValueError(
            f"chunk_overlap ({config.chunk_overlap}) must be < chunk_size ({config.chunk_size})"
        )
    return config


PRICE_TABLE_DATE = "2026-12-09"

# USD per 1M tokens: (input_per_1m, output_per_1m)
MODEL_PRICING: dict[str, tuple[float, float]] = {
    "gpt-4o-mini": (0.15, 0.60),
    "claude-3-5-haiku-latest": (0.80, 4.00),
    "openai/gpt-oss-20b": (0.075, 0.30),
    "openai/gpt-oss-120b": (0.15, 0.60),
    "qwen/qwen3.8-27b": (0.10, 0.30),
    "gemini-3.5-flash-lite": (0.075, 0.30),
    "models/gemini-3.5-flash-lite": (0.075, 0.30),
    "gemini-3.1-flash-lite": (0.075, 0.30),
    "models/gemini-3.1-flash-lite": (0.075, 0.30),
    "gemini-3-flash-preview": (0.15, 0.60),
    # Backup judge (Mistral Large 1T tier list estimate as of 2026-12-09)
    "mistralai/mistral-large-4-1t-a52b": (2.00, 6.00),
    # Explicit 0.0 entries for local/free-tier and test stub models
    "llama3.2": (0.0, 0.0),  # Local Ollama inference ($0.00 API cost)
    "fake-model": (0.0, 0.0),  # Unit-test stub ($0.00)
    "stub-model": (0.0, 0.0),  # Unit-test stub ($0.00)
}


def estimate_cost_usd(model: str, input_tokens: int, output_tokens: int) -> float:
    """Estimate USD cost for a single call using the dated MODEL_PRICING table."""
    if model not in MODEL_PRICING:
        raise ValueError(
            f"Model {model!r} is missing from MODEL_PRICING (dated {PRICE_TABLE_DATE})."
        )
    in_rate, out_rate = MODEL_PRICING[model]
    cost = (input_tokens / 1_000_000) * in_rate + (output_tokens / 1_000_000) * out_rate
    return round(cost, 8)
