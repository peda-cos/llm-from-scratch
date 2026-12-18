from __future__ import annotations

import copy
import json
import threading
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import h5py
import pytest

from main import (
    ByteTokenizer,
    ChecksumMismatch,
    CorpusDocument,
    DocumentFormatError,
    IndexFormatError,
    MmapTokenStore,
    ShardFormatError,
    ShardedTokenizationPipeline,
    TOKENS_DTYPE,
    ShardIndex,
    TokenValueError,
    _validate_tokens_dataset,
    load_shard_index,
    read_jsonl_documents,
    verify_shards,
    write_shard_index,
)
from support import build_corpus, shard_path


def _jsonl_payload(built: Any) -> dict[str, Any]:
    payload: dict[str, Any] = json.loads(built.index_path.read_text(encoding="utf-8"))
    return payload


def test_pipeline_writes_boundaries_and_a_consistent_index(
    tmp_path: Path,
) -> None:
    built = build_corpus(tmp_path)
    assert built.index.total_tokens == int(built.reference.size)
    assert built.index.vocab_size == 257
    assert built.index.boundary_token_id == 256
    assert built.index.chunk_size == 8
    assert not list(tmp_path.glob("*.partial"))
    assert not list(tmp_path.glob("*.tmp"))

    for record in built.index.shards:
        expected = built.shard_streams[record.shard_id]
        assert record.token_count == int(expected.size)
        assert record.document_count == len(built.documents[record.shard_id])
        assert expected[-1] == built.tokenizer.boundary_token_id
        with h5py.File(shard_path(built, record.shard_id), "r") as handle:
            dataset = handle["tokens"]
            assert dataset[:].tolist() == expected.tolist()
            assert int(dataset.attrs["token_count"]) == record.token_count
            assert dataset.attrs["sha256"] == record.sha256

    payload = _jsonl_payload(built)
    assert payload["schema_version"] == 1
    assert payload["generator"] == "hdf5-tokenized-corpus/0.1.0"
    assert payload["total_tokens"] == built.index.total_tokens
    assert [shard["shard_id"] for shard in payload["shards"]] == [
        shard.shard_id for shard in built.index.shards
    ]


def test_pipeline_preserves_an_empty_input_shard(tmp_path: Path) -> None:
    documents = {
        "shard-empty": (),
        "shard-data": (CorpusDocument("only", "one document"),),
    }
    built = build_corpus(tmp_path, documents=documents)
    assert built.index.shards[0].shard_id == "shard-empty"
    assert built.index.shards[0].token_count == 0
    assert built.index.shards[0].document_count == 0
    assert built.index.shards[1].token_count == int(
        built.shard_streams["shard-data"].size
    )

    with MmapTokenStore(built.index_path) as store:
        assert store.num_tokens == int(built.reference.size)
        assert store.get_slice(0, store.num_tokens).tolist() == (
            built.reference.tolist()
        )


def test_jsonl_reader_parses_documents_and_rejects_bad_lines(
    tmp_path: Path,
) -> None:
    good = tmp_path / "good.jsonl"
    good.write_text(
        '{"id": "doc-1", "text": "hello"}\n'
        "\n"
        '{"id": "doc-2", "text": "Olá 🚀"}\n',
        encoding="utf-8",
    )
    documents = list(read_jsonl_documents(good))
    assert [document.document_id for document in documents] == ["doc-1", "doc-2"]
    assert documents[1].text == "Olá 🚀"

    for line in (
        '{"id": 3, "text": "bad id"}\n',
        '{"id": "doc-3"}\n',
        "not json\n",
        '["not", "an", "object"]\n',
    ):
        path = tmp_path / "bad.jsonl"
        path.write_text(line, encoding="utf-8")
        with pytest.raises(DocumentFormatError, match="bad.jsonl"):
            list(read_jsonl_documents(path))

    with pytest.raises(DocumentFormatError, match="cannot read JSONL"):
        list(read_jsonl_documents(tmp_path / "missing.jsonl"))


def test_pipeline_rejects_unsafe_ids_and_invalid_boundaries(
    tmp_path: Path,
) -> None:
    pipeline = ShardedTokenizationPipeline(tmp_path, ByteTokenizer(), chunk_size=8)
    with pytest.raises(ValueError, match="unsafe shard id"):
        pipeline.run({"../escape": []})

    class BadBoundaryTokenizer(ByteTokenizer):
        @property
        def boundary_token_id(self) -> int:
            return 257

    with pytest.raises(ValueError, match="boundary_token_id"):
        ShardedTokenizationPipeline(tmp_path, BadBoundaryTokenizer())


def test_pipeline_removes_the_partial_shard_when_input_fails(
    tmp_path: Path,
) -> None:
    pipeline = ShardedTokenizationPipeline(tmp_path, ByteTokenizer(), chunk_size=8)

    def failing_documents() -> Iterator[CorpusDocument]:
        yield CorpusDocument("first", "this document is written")
        raise RuntimeError("simulated input failure")

    with pytest.raises(RuntimeError, match="simulated input failure"):
        pipeline.run({"shard-0000": failing_documents()})
    assert not list(tmp_path.glob("*.partial"))
    assert not (tmp_path / "shards.json").exists()


def test_verify_shards_reports_and_detects_corruption(tmp_path: Path) -> None:
    built = build_corpus(tmp_path)
    report = verify_shards(built.index_path)
    assert report.shards_checked == len(built.index.shards)
    assert report.tokens_checked == built.index.total_tokens
    assert report.bytes_checked == sum(
        shard.byte_size for shard in built.index.shards
    )

    path = shard_path(built, "shard-0000")
    with h5py.File(path, "r+") as handle:
        dataset = handle["tokens"]
        original = int(dataset[0])
        dataset[0] = (original + 1) % 256
    with pytest.raises(ChecksumMismatch, match="shard-0000"):
        verify_shards(built.index_path)


def test_verify_shards_detects_missing_and_wrong_sized_files(
    tmp_path: Path,
) -> None:
    built = build_corpus(tmp_path / "missing")
    shard_path(built, "shard-0000").unlink()
    with pytest.raises(ShardFormatError, match="missing"):
        verify_shards(built.index_path)

    built = build_corpus(tmp_path / "size")
    path = shard_path(built, "shard-0000")
    with path.open("ab") as handle:
        handle.write(b"\x00")
    with pytest.raises(ShardFormatError, match="byte size"):
        verify_shards(built.index_path)


def test_index_validation_rejects_each_contract_violation(
    tmp_path: Path,
) -> None:
    built = build_corpus(tmp_path)
    base = _jsonl_payload(built)

    wrong_version = copy.deepcopy(base)
    wrong_version["schema_version"] = 2
    with pytest.raises(IndexFormatError, match="schema_version"):
        ShardIndex.from_dict(wrong_version)

    wrong_total = copy.deepcopy(base)
    wrong_total["total_tokens"] += 1
    with pytest.raises(IndexFormatError, match="total_tokens"):
        ShardIndex.from_dict(wrong_total)

    upper_sha = copy.deepcopy(base)
    upper_sha["shards"][0]["sha256"] = "A" * 64
    with pytest.raises(IndexFormatError, match="sha256"):
        ShardIndex.from_dict(upper_sha)

    traversal = copy.deepcopy(base)
    traversal["shards"][0]["path"] = "../escape.h5"
    with pytest.raises(IndexFormatError, match="bare filename"):
        ShardIndex.from_dict(traversal)

    duplicate = copy.deepcopy(base)
    duplicate["shards"].append(copy.deepcopy(duplicate["shards"][0]))
    duplicate["total_tokens"] += duplicate["shards"][0]["token_count"]
    with pytest.raises(IndexFormatError, match="duplicate shard"):
        ShardIndex.from_dict(duplicate)

    with pytest.raises(IndexFormatError, match="cannot read shard index"):
        load_shard_index(tmp_path / "missing-index.json")


def test_jsonl_reader_synthesizes_missing_id_and_rejects_bad_lines(
    tmp_path: Path,
) -> None:
    source = tmp_path / "sample.jsonl"
    source.write_text('{"text": "hello"}\n', encoding="utf-8")
    documents = list(read_jsonl_documents(source))
    assert [document.document_id for document in documents] == ["sample:000001"]
    assert documents[0].text == "hello"

    bad_id = tmp_path / "bad-id.jsonl"
    bad_id.write_text('{"id": "", "text": "x"}\n', encoding="utf-8")
    with pytest.raises(DocumentFormatError):
        list(read_jsonl_documents(bad_id))

    invalid_utf8 = tmp_path / "invalid.jsonl"
    invalid_utf8.write_bytes(b"\xff\n")
    with pytest.raises(DocumentFormatError, match=r"invalid\.jsonl:1"):
        list(read_jsonl_documents(invalid_utf8))


def test_hdf5_validation_rejects_groups_bad_dtype_and_attrs(
    tmp_path: Path,
) -> None:
    record = build_corpus(tmp_path / "built").index.shards[0]
    checks = [
        ("group", "group", TOKENS_DTYPE, 8),
        ("big-endian", "dataset", ">u4", 8),
        ("string-attr", "dataset", TOKENS_DTYPE, "8"),
    ]
    for name, kind, dtype, attr_value in checks:
        path = tmp_path / f"{name}.h5"
        with h5py.File(path, "w") as handle:
            if kind == "group":
                handle.create_group("tokens")
                dataset = handle["tokens"]
            else:
                dataset = handle.create_dataset(
                    "tokens",
                    data=[1, 2, 3, 4, 5, 6, 7, 8],
                    dtype=dtype,
                    chunks=(8,),
                )
                dataset.attrs["token_count"] = attr_value
        with h5py.File(path, "r") as handle:
            with pytest.raises(ShardFormatError):
                _validate_tokens_dataset(handle["tokens"], record, 8)


def test_concurrent_index_writes_leave_complete_file(tmp_path: Path) -> None:
    path = tmp_path / "shards.json"
    indices = [
        ShardIndex(
            chunk_size=chunk,
            vocab_size=257,
            boundary_token_id=256,
            total_tokens=0,
            shards=(),
        )
        for chunk in (8, 16, 32, 64)
    ]
    barrier = threading.Barrier(len(indices))
    errors: list[BaseException] = []

    def writer(index: ShardIndex) -> None:
        try:
            barrier.wait()
            write_shard_index(path, index)
        except BaseException as exc:  # pragma: no cover - observed below
            errors.append(exc)

    threads = [
        threading.Thread(target=writer, args=(index,)) for index in indices
    ]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    assert not errors
    observed = json.loads(path.read_text(encoding="utf-8"))
    assert observed["chunk_size"] in {8, 16, 32, 64}
    assert not list(tmp_path.glob("*.tmp"))


class _InvalidTokenTokenizer:
    vocab_size = 257
    boundary_token_id = 256

    def __init__(self, bad_token: int) -> None:
        self.bad_token = bad_token

    def encode(self, text: str) -> list[int]:
        return [self.bad_token] if text == "bad" else [1]


def test_pipeline_rejects_invalid_token_ids_without_artifacts(
    tmp_path: Path,
) -> None:
    for bad_token in (257, -1, 256):
        workdir = tmp_path / f"bad-{bad_token}"
        pipeline = ShardedTokenizationPipeline(
            workdir, _InvalidTokenTokenizer(bad_token), chunk_size=8
        )
        with pytest.raises(TokenValueError):
            pipeline.run(
                {
                    "shard-0000": (
                        CorpusDocument("a-1", "bad"),
                        CorpusDocument("a-2", "ok"),
                    )
                }
            )
        assert not (workdir / "shards.json").exists()
        assert not list(workdir.glob("*.partial"))
