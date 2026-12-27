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
    BasicContextBuilder,
    ContextBuilderResult,
    GlobalContextBuilder,
    LocalContextBuilder,
)
from graphrag.query.question_gen.local_gen import LocalQuestionGen
from graphrag.query.structured_search.base import SearchResult
from graphrag.query.structured_search.basic_search.search import BasicSearch
from graphrag.query.structured_search.drift_search.search import DRIFTSearch
from graphrag.query.structured_search.global_search.search import GlobalSearch
from graphrag.query.structured_search.local_search.search import LocalSearch


class _FakeTokenizer:
    def encode(self, text: str) -> list[str]:
        return text.split()

    def num_tokens(self, text: str) -> int:
        return len(self.encode(text))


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
        model_timeout: float | None = None,
    ) -> None:
        self.tokenizer = _FakeTokenizer()
        self._timeout = model_timeout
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


class _FakeBasicContextBuilder(BasicContextBuilder):
    def build_context(
        self,
        query: str,
        conversation_history: Any = None,
        **kwargs: Any,
    ) -> ContextBuilderResult:
        return ContextBuilderResult(
            context_chunks="basic context",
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


def _basic_engine(model: _FakeModel) -> BasicSearch:
    return BasicSearch(
        model=cast("Any", model),
        context_builder=_FakeBasicContextBuilder(),
        tokenizer=cast("Any", _FakeTokenizer()),
        model_params={"timeout": 0.05},
    )


def _question_gen(model: _FakeModel) -> LocalQuestionGen:
    return LocalQuestionGen(
        model=cast("Any", model),
        context_builder=_FakeLocalContextBuilder(),
        tokenizer=cast("Any", _FakeTokenizer()),
        system_prompt="ctx {context_data} n={question_count}",
        model_params={"timeout": 0.05},
    )


def _drift_engine(model: _FakeModel) -> DRIFTSearch:
    engine = object.__new__(DRIFTSearch)
    engine.model = cast("Any", model)
    engine.callbacks = []
    engine.context_builder = cast(
        "Any",
        SimpleNamespace(
            reduce_system_prompt="{context_data} {response_type}",
            response_type="multiple paragraphs",
            config=SimpleNamespace(
                reduce_temperature=0,
                reduce_max_completion_tokens=100,
            ),
        ),
    )

    async def fake_search(**kwargs: Any) -> SearchResult:
        await asyncio.sleep(0)
        return SearchResult(
            response="state",
            context_data={},
            context_text="",
            completion_time=0.0,
            llm_calls=0,
            prompt_tokens=0,
            output_tokens=0,
        )

    cast("Any", engine).search = fake_search
    return engine


@pytest.mark.asyncio
async def test_basic_search_hang_after_first_chunk_raises_timeout() -> None:
    model = _FakeModel(stream_script=[(0.0, "partial"), (0.0, None)])
    engine = _basic_engine(model)
    start = time.monotonic()
    with pytest.raises(TimeoutError, match="idle"):
        await engine.search("query")
    assert time.monotonic() - start < 2


@pytest.mark.asyncio
async def test_basic_search_normal_multi_chunk_stream_assembles_response() -> None:
    model = _FakeModel(stream_script=[(0.0, "final "), (0.0, "answer")])
    engine = _basic_engine(model)
    result = await engine.search("query")
    assert result.response == "final answer"


@pytest.mark.asyncio
async def test_basic_stream_search_hang_after_first_chunk_raises_timeout() -> None:
    model = _FakeModel(stream_script=[(0.0, "partial"), (0.0, None)])
    engine = _basic_engine(model)
    start = time.monotonic()
    with pytest.raises(TimeoutError, match="idle"):
        async for _ in engine.stream_search("query"):
            pass
    assert time.monotonic() - start < 2


@pytest.mark.asyncio
async def test_basic_stream_search_normal_stream_yields_chunks() -> None:
    model = _FakeModel(stream_script=[(0.0, "final "), (0.0, "answer")])
    engine = _basic_engine(model)
    chunks = [chunk async for chunk in engine.stream_search("query")]
    assert "".join(chunks) == "final answer"


@pytest.mark.asyncio
async def test_question_gen_agenerate_hang_after_first_chunk_raises_timeout() -> None:
    model = _FakeModel(stream_script=[(0.0, "partial"), (0.0, None)])
    engine = _question_gen(model)
    start = time.monotonic()
    with pytest.raises(TimeoutError, match="idle"):
        await engine.agenerate([], "ctx", 2)
    assert time.monotonic() - start < 2


@pytest.mark.asyncio
async def test_question_gen_agenerate_normal_stream_returns_questions() -> None:
    model = _FakeModel(stream_script=[(0.0, "q1\n"), (0.0, "q2")])
    engine = _question_gen(model)
    result = await engine.agenerate([], "ctx", 2)
    assert result.response == ["q1", "q2"]


@pytest.mark.asyncio
async def test_question_gen_generate_hang_after_first_chunk_raises_timeout() -> None:
    model = _FakeModel(stream_script=[(0.0, "partial"), (0.0, None)])
    engine = _question_gen(model)
    start = time.monotonic()
    with pytest.raises(TimeoutError, match="idle"):
        await engine.generate([], "ctx", 2)
    assert time.monotonic() - start < 2


@pytest.mark.asyncio
async def test_question_gen_generate_normal_stream_returns_questions() -> None:
    model = _FakeModel(stream_script=[(0.0, "q1\n"), (0.0, "q2")])
    engine = _question_gen(model)
    result = await engine.generate([], "ctx", 2)
    assert result.response == ["q1", "q2"]


@pytest.mark.asyncio
async def test_drift_stream_hang_after_first_chunk_raises_timeout() -> None:
    model = _FakeModel(
        stream_script=[(0.0, "partial"), (0.0, None)], model_timeout=0.05
    )
    engine = _drift_engine(model)
    start = time.monotonic()
    with pytest.raises(TimeoutError, match="idle"):
        async for _ in engine.stream_search("query"):
            pass
    assert time.monotonic() - start < 2


@pytest.mark.asyncio
async def test_drift_stream_normal_stream_yields_chunks() -> None:
    model = _FakeModel(stream_script=[(0.0, "final "), (0.0, "answer")])
    engine = _drift_engine(model)
    chunks = [chunk async for chunk in engine.stream_search("query")]
    assert "".join(chunks) == "final answer"
