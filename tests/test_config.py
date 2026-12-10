from pathlib import Path

import pytest

from app.config import EvalConfig, load_config


def test_config_hash_is_deterministic_across_key_order(tmp_path: Path) -> None:
    yaml_a = tmp_path / "a.yaml"
    yaml_b = tmp_path / "b.yaml"
    yaml_a.write_text(
        "model: gpt-4o-mini\nprompt_version: v1\nretriever_k: 3\n"
        "chunk_size: 400\ntemperature: 0.0\nseed: 42\n",
        encoding="utf-8",
    )
    yaml_b.write_text(
        "seed: 42\ntemperature: 0.0\nchunk_size: 400\nretriever_k: 3\n"
        "prompt_version: v1\nmodel: gpt-4o-mini\n",
        encoding="utf-8",
    )
    cfg_a = load_config(yaml_a)
    cfg_b = load_config(yaml_b)
    assert cfg_a.config_hash == cfg_b.config_hash
    assert len(cfg_a.config_hash) == 12
    cfg_v3 = EvalConfig(model="gpt-4o-mini", prompt_version="v3")
    assert cfg_v3.config_hash != cfg_a.config_hash


def test_run_hash_changes_on_prompt_or_dataset_and_ignores_timestamp() -> None:
    cfg = EvalConfig(model="gpt-4o-mini", temperature=0.0, seed=42)
    h_base = cfg.run_hash(b"prompt v1", b"dataset v1")
    h_same = cfg.run_hash(b"prompt v1", b"dataset v1")
    h_prompt_edit = cfg.run_hash(b"prompt v1 edited", b"dataset v1")
    h_data_edit = cfg.run_hash(b"prompt v1", b"dataset v1 edited")
    h_seed_edit = EvalConfig(model="gpt-4o-mini", temperature=0.0, seed=99).run_hash(
        b"prompt v1", b"dataset v1"
    )

    assert h_base == h_same
    assert h_base != h_prompt_edit
    assert h_base != h_data_edit
    assert h_base != h_seed_edit


def test_load_config_rejects_overlap_ge_chunk_size(tmp_path: Path) -> None:
    bad = tmp_path / "bad.yaml"
    bad.write_text("model: gpt-4o-mini\nchunk_size: 100\nchunk_overlap: 100\n", encoding="utf-8")
    with pytest.raises(ValueError, match="chunk_overlap"):
        load_config(bad)


def test_corpus_sha256_is_deterministic_and_folded_into_config_hash(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import app.config as cfg_mod

    docs_a = tmp_path / "docs_a"
    docs_a.mkdir()
    (docs_a / "a.md").write_bytes(b"# Title\nHello\n")
    docs_b = tmp_path / "docs_b"
    docs_b.mkdir()
    (docs_b / "a.md").write_bytes(b"# Title\r\nHello\r\n")
    docs_c = tmp_path / "docs_c"
    docs_c.mkdir()
    (docs_c / "a.md").write_bytes(b"# Title\nChanged\n")

    sha_a = cfg_mod.compute_corpus_sha256(docs_a)
    sha_b = cfg_mod.compute_corpus_sha256(docs_b)
    sha_c = cfg_mod.compute_corpus_sha256(docs_c)
    assert len(sha_a) == 64
    assert sha_a == sha_b
    assert sha_a != sha_c

    cfg = EvalConfig(model="gpt-4o-mini", prompt_version="v1")
    monkeypatch.setattr(cfg_mod, "DEFAULT_CORPUS_DIR", docs_a)
    h_a = cfg.config_hash
    monkeypatch.setattr(cfg_mod, "DEFAULT_CORPUS_DIR", docs_c)
    h_c = cfg.config_hash
    assert h_a != h_c

    # Flipping a single byte in one corpus markdown file changes corpus_sha256 and config_hash
    docs_1byte = tmp_path / "docs_1byte"
    docs_1byte.mkdir()
    (docs_1byte / "a.md").write_bytes(b"# Title\nHellp\n")
    assert cfg_mod.compute_corpus_sha256(docs_1byte) != sha_a
    monkeypatch.setattr(cfg_mod, "DEFAULT_CORPUS_DIR", docs_1byte)
    assert cfg.config_hash != h_a
