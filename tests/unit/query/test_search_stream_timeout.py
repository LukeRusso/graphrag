# Copyright (C) 2026 luke russo

import asyncio
import json
import time
from types import SimpleNamespace
from typing import Any, cast

import pandas as pd
import pytest
from graphrag.prompts.query.global_search_reduce_system_prompt import NO_DATA_ANSWER
from graphrag.query.context_builder.builders import (
    ContextBuilderResult,
    GlobalContextBuilder,
    LocalContextBuilder,
)
from graphrag.query.structured_search.global_search.search import GlobalSearch
from graphrag.query.structured_search.local_search.search import LocalSearch


class _FakeTokenizer:
    def encode(self, text: str) -> list[str]:
        return text.split()


def _chunk(text: str) -> Any:
    return SimpleNamespace(
        choices=[SimpleNamespace(delta=SimpleNamespace(content=text))]
    )


class _FakeModel:
    def __init__(
        self,
        map_payloads: list[str] | None = None,
        stream_script: list[tuple[float, str | None]] | None = None,
        map_hangs: bool = False,
    ) -> None:
        self.tokenizer = _FakeTokenizer()
        self.map_payloads = map_payloads or []
        self.stream_script = stream_script or [(0.0, "final answer")]
        self.map_hangs = map_hangs
        self.map_calls = 0

    async def completion_async(self, **kwargs: Any) -> Any:
        if kwargs.get("stream"):
            return self._stream(self.stream_script)
        if self.map_hangs:
            return self._stream([(0.0, None)])
        payload = self.map_payloads[self.map_calls]
        self.map_calls += 1
        return self._stream([(0.0, payload)])

    async def _stream(self, script: list[tuple[float, str | None]]) -> Any:
        for delay, text in script:
            if delay:
                await asyncio.sleep(delay)
            if text is None:
                await asyncio.sleep(3600)
            assert text is not None
            yield _chunk(text)


def _records() -> dict[str, pd.DataFrame]:
    return {
        "reports": pd.DataFrame({
            "id": ["1", "2"],
            "title": ["Alpha", "Beta"],
            "summary": ["first", "second"],
        })
    }


class _FakeGlobalContextBuilder(GlobalContextBuilder):
    async def build_context(
        self,
        query: str,
        conversation_history: Any = None,
        **kwargs: Any,
    ) -> ContextBuilderResult:
        return ContextBuilderResult(
            context_chunks=["batch one", "batch two"],
            context_records=_records(),
        )


class _FakeLocalContextBuilder(LocalContextBuilder):
    def build_context(
        self,
        query: str,
        conversation_history: Any = None,
        **kwargs: Any,
    ) -> ContextBuilderResult:
        return ContextBuilderResult(
            context_chunks="local context",
            context_records=_records(),
        )


def _payload(description: str, score: int) -> str:
    return json.dumps({"points": [{"description": description, "score": score}]})


def _global_engine(
    model: _FakeModel,
    reduce_llm_params: dict[str, Any] | None = None,
    map_llm_params: dict[str, Any] | None = None,
) -> GlobalSearch:
    return GlobalSearch(
        model=cast("Any", model),
        context_builder=_FakeGlobalContextBuilder(),
        tokenizer=cast("Any", _FakeTokenizer()),
        json_mode=False,
        map_llm_params=map_llm_params or {},
        reduce_llm_params=reduce_llm_params or {},
    )


def _map_payloads() -> list[str]:
    return [_payload("Alpha", 10), _payload("Gamma", 5)]


@pytest.mark.asyncio
async def test_reduce_hang_after_first_chunk_raises_timeout_from_search() -> None:
    model = _FakeModel(
        map_payloads=_map_payloads(),
        stream_script=[(0.0, "partial"), (0.0, None)],
    )
    engine = _global_engine(model, reduce_llm_params={"timeout": 0.05})
    start = time.monotonic()
    with pytest.raises(TimeoutError, match="idle"):
        await engine.search("query")
    assert time.monotonic() - start < 2


@pytest.mark.asyncio
async def test_stream_reduce_hang_raises_timeout_from_stream_search() -> None:
    model = _FakeModel(
        map_payloads=_map_payloads(),
        stream_script=[(0.0, "partial"), (0.0, None)],
    )
    engine = _global_engine(model, reduce_llm_params={"timeout": 0.05})
    start = time.monotonic()
    with pytest.raises(TimeoutError, match="idle"):
        async for _ in engine.stream_search("query"):
            pass
    assert time.monotonic() - start < 2


@pytest.mark.asyncio
async def test_reduce_normal_multi_chunk_stream_assembles_response() -> None:
    model = _FakeModel(
        map_payloads=_map_payloads(),
        stream_script=[(0.0, "final "), (0.0, "answer")],
    )
    engine = _global_engine(model, reduce_llm_params={"timeout": 0.05})
    result = await engine.search("query")
    assert result.response == "final answer"


@pytest.mark.asyncio
async def test_reduce_first_chunk_may_exceed_idle_bound_within_first_bound() -> None:
    model = _FakeModel(
        map_payloads=_map_payloads(),
        stream_script=[(0.75, "final "), (0.0, "answer")],
    )
    engine = _global_engine(model, reduce_llm_params={"timeout": 0.5})
    result = await engine.search("query")
    assert result.response == "final answer"


@pytest.mark.asyncio
async def test_map_batch_hangs_are_bounded_and_swallowed_per_batch() -> None:
    model = _FakeModel(map_hangs=True)
    engine = _global_engine(model, map_llm_params={"timeout": 0.05})
    start = time.monotonic()
    result = await engine.search("query")
    assert time.monotonic() - start < 2
    assert result.response == NO_DATA_ANSWER
    assert all(
        response.response == [{"answer": "", "score": 0}]
        for response in result.map_responses
    )


@pytest.mark.asyncio
async def test_local_search_hang_after_first_chunk_raises_timeout() -> None:
    model = _FakeModel(stream_script=[(0.0, "partial"), (0.0, None)])
    engine = LocalSearch(
        model=cast("Any", model),
        context_builder=_FakeLocalContextBuilder(),
        tokenizer=cast("Any", _FakeTokenizer()),
        model_params={"timeout": 0.05},
    )
    start = time.monotonic()
    with pytest.raises(TimeoutError, match="idle"):
        await engine.search("query")
    assert time.monotonic() - start < 2
