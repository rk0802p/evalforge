from app.chunker import chunk_text
from app.config import EvalConfig
from app.llm import LLMResponse
from app.rag import RAGPipeline
from app.vector_store import FAISSVectorStore


class StubLLMClient:
    def __init__(self, reply: str) -> None:
        self._reply = reply
        self.last_prompt: str = ""

    def generate(
        self,
        prompt: str,
        system: str | None = None,
        temperature: float = 0.0,
    ) -> LLMResponse:
        self.last_prompt = prompt
        return LLMResponse(
            content=self._reply,
            model="stub-model",
            provider="stub",
            input_tokens=20,
            output_tokens=5,
        )


def test_chunk_text_respects_size_and_overlap() -> None:
    text = "a" * 250
    chunks = chunk_text(text, source="doc.md", chunk_size=100, chunk_overlap=20)
    assert len(chunks) == 3
    assert chunks[0].chunk_id == "doc.md::chunk_0"
    assert len(chunks[0].text) == 100


def test_faiss_store_retrieves_relevant_chunk() -> None:
    chunks = chunk_text(
        "FastAPI returns 422 for invalid path parameters.\n\n"
        "BackgroundTasks runs functions after returning a response.",
        source="fastapi.md",
        chunk_size=70,
        chunk_overlap=10,
    )
    store = FAISSVectorStore()
    store.add(chunks)
    hits = store.search("non-integer path parameter 422", k=1)
    assert len(hits) == 1
    assert "422" in hits[0].chunk.text


def test_rag_pipeline_answers_with_config_hash() -> None:
    cfg = EvalConfig(model="stub-model", retriever_k=1, prompt_version="v1")
    store = FAISSVectorStore()
    store.add(chunk_text("FastAPI uses Pydantic BaseModel for request bodies.", source="doc.md"))
    stub = StubLLMClient("FastAPI uses Pydantic BaseModel.")
    pipeline = RAGPipeline(config=cfg, vector_store=store, llm_client=stub)

    result = pipeline.answer("How do you declare a request body?")
    assert result.config_hash == cfg.config_hash
    assert "BaseModel" in result.answer
    assert len(result.retrieved_chunks) == 1
    assert "Pydantic BaseModel" in stub.last_prompt


def test_rag_pipeline_renders_only_section_ids_in_v3_prompt() -> None:
    cfg = EvalConfig(model="stub-model", retriever_k=1, prompt_version="v3")
    store = FAISSVectorStore()
    chunks = chunk_text(
        "FastAPI uses Pydantic BaseModel.",
        source="tutorial/body.md",
        section_ids=["tutorial/body.md#declare-it"],
    )
    store.add(chunks)
    stub = StubLLMClient(
        '{"answer": "Use BaseModel.", "refused": false, '
        '"cited_section_ids": ["tutorial/body.md#declare-it"]}'
    )
    pipeline = RAGPipeline(config=cfg, vector_store=store, llm_client=stub)

    result = pipeline.answer("How do I declare a body?")
    assert "[tutorial/body.md#declare-it]\n" in stub.last_prompt
    assert "::chunk_0" not in stub.last_prompt
    assert result.cited_section_ids == ["tutorial/body.md#declare-it"]


def test_rag_pipeline_renders_one_block_per_section_and_forwards_seed() -> None:
    from app.vector_store import DocumentChunk

    class SeedAwareStub:
        def __init__(self) -> None:
            self.last_prompt: str = ""
            self.last_seed: int | None = None

        def generate(
            self,
            prompt: str,
            system: str | None = None,
            temperature: float = 0.0,
            *,
            seed: int | None = None,
        ) -> LLMResponse:
            self.last_prompt = prompt
            self.last_seed = seed
            return LLMResponse(
                content=(
                    '{"answer": "Both sections.", "refused": false, '
                    '"cited_section_ids": ["doc.md#sec1", "doc.md#sec2"]}'
                ),
                model="stub-model",
                provider="stub",
            )

    cfg = EvalConfig(model="stub-model", retriever_k=1, prompt_version="v3", seed=99)
    store = FAISSVectorStore()
    store.add(
        [
            DocumentChunk(
                chunk_id="doc.md::chunk_0",
                text="Shared overlapping section text.",
                source="doc.md",
                section_ids=["doc.md#sec1", "doc.md#sec2"],
            )
        ]
    )
    stub = SeedAwareStub()
    pipeline = RAGPipeline(config=cfg, vector_store=store, llm_client=stub)

    pipeline.answer("Tell me about sec1 and sec2")
    assert "[doc.md#sec1, doc.md#sec2]" not in stub.last_prompt
    assert "[doc.md#sec1]\nShared overlapping section text." in stub.last_prompt
    assert "[doc.md#sec2]\nShared overlapping section text." in stub.last_prompt
    assert stub.last_seed == 99
