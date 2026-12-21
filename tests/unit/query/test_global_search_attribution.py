# Copyright (C) 2026 luke russo

import json
from types import SimpleNamespace
from typing import Any, cast

import pandas as pd
import pytest
from graphrag.query.context_builder.builders import (
    ContextBuilderResult,
    GlobalContextBuilder,
)
from graphrag.query.context_builder.conversation_history import (
    ConversationHistory,
)
from graphrag.query.structured_search.base import SearchResult
from graphrag.query.structured_search.global_search.search import (
    GlobalSearch,
    GlobalSearchResult,
    _batch_report_ids,
    _filter_context_records,
    _parse_citation_ids,
    compute_contributing_context,
)

BATCH_ONE = "-----Reports-----\nid|title|summary\n1|Alpha|first\n2|Beta|second\n"
BATCH_TWO = "id|title|summary\n3|Gamma|third\n4|Delta|fourth\n"


def _records() -> dict[str, pd.DataFrame]:
    return {
        "reports": pd.DataFrame({
            "id": ["1", "2", "3", "4"],
            "title": ["Alpha", "Beta", "Gamma", "Delta"],
            "summary": ["first", "second", "third", "fourth"],
        })
    }


def _map_response(
    points: list[dict[str, Any]], batch_text: str = BATCH_ONE
) -> SearchResult:
    return SearchResult(
        response=points,
        context_data=batch_text,
        context_text=batch_text,
        completion_time=0.0,
        llm_calls=0,
        prompt_tokens=0,
        output_tokens=0,
    )


def _ids(records: dict[str, pd.DataFrame]) -> list[str]:
    return records["reports"]["id"].tolist()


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
        map_payloads: list[str],
        final_parts: list[str] | None = None,
    ) -> None:
        self.tokenizer = _FakeTokenizer()
        self.map_payloads = map_payloads
        self.map_calls = 0
        self.final_parts = final_parts or ["final answer"]

    async def completion_async(self, **kwargs: Any) -> Any:
        if kwargs.get("stream"):
            return self._stream_parts(self.final_parts)
        payload = self.map_payloads[self.map_calls]
        self.map_calls += 1
        return self._stream(payload)

    async def _stream(self, text: str) -> Any:
        yield _chunk(text)

    async def _stream_parts(self, parts: list[str]) -> Any:
        for part in parts:
            yield _chunk(part)


class _FakeContextBuilder(GlobalContextBuilder):
    async def build_context(
        self,
        query: str,
        conversation_history: ConversationHistory | None = None,
        **kwargs: Any,
    ) -> ContextBuilderResult:
        return ContextBuilderResult(
            context_chunks=[BATCH_ONE, BATCH_TWO],
            context_records=_records(),
        )


def _engine(
    map_payloads: list[str], final_parts: list[str] | None = None
) -> GlobalSearch:
    return GlobalSearch(
        model=cast("Any", _FakeModel(map_payloads, final_parts=final_parts)),
        context_builder=_FakeContextBuilder(),
        tokenizer=cast("Any", _FakeTokenizer()),
        json_mode=False,
    )


def test_parse_citation_ids_handles_multiple_citations_and_more() -> None:
    answer = "Alpha [Data: Reports (1, 2, +more)] and more [Data: Reports ( 3 , 4 )]."
    assert _parse_citation_ids(answer) == {1, 2, 3, 4}


def test_parse_citation_ids_ignores_non_numeric_tokens() -> None:
    assert _parse_citation_ids("[Data: Reports (report ids)]") == set()
    assert _parse_citation_ids("no citation") == set()
    assert _parse_citation_ids(None) == set()


def test_batch_report_ids_parses_each_batch_table() -> None:
    assert _batch_report_ids(BATCH_ONE) == {1, 2}
    assert _batch_report_ids(BATCH_TWO) == {3, 4}


def test_cited_mode_filters_to_cited_reports() -> None:
    responses = [
        _map_response(
            [{"answer": "Alpha [Data: Reports (1)]", "score": 10}], BATCH_ONE
        ),
        _map_response(
            [{"answer": "Gamma [Data: Reports (3, +more)]", "score": 5}],
            BATCH_TWO,
        ),
    ]
    contributing, mode = compute_contributing_context(
        responses, _records(), context_chunks=[BATCH_ONE, BATCH_TWO]
    )
    assert mode == "cited"
    assert _ids(contributing) == ["1", "3"]


def test_citation_from_another_batch_is_not_valid_for_this_batch() -> None:
    responses = [
        _map_response(
            [{"answer": "Wrong batch [Data: Reports (3)]", "score": 10}],
            BATCH_ONE,
        ),
        _map_response([{"answer": "Gamma [Data: Reports (3)]", "score": 5}], BATCH_TWO),
    ]
    contributing, mode = compute_contributing_context(
        responses, _records(), context_chunks=[BATCH_ONE, BATCH_TWO]
    )
    assert mode == "batch"
    assert _ids(contributing) == ["1", "2", "3"]


def test_batch_fallback_covers_whole_batch_for_uncited_point() -> None:
    responses = [
        _map_response(
            [{"answer": "Alpha [Data: Reports (2)]", "score": 10}], BATCH_ONE
        ),
        _map_response([{"answer": "No citation here", "score": 5}], BATCH_TWO),
    ]
    contributing, mode = compute_contributing_context(
        responses, _records(), context_chunks=[BATCH_ONE, BATCH_TWO]
    )
    assert mode == "batch"
    assert _ids(contributing) == ["2", "3", "4"]


def test_invalid_citation_falls_back_to_batch() -> None:
    responses = [
        _map_response(
            [{"answer": "Bogus [Data: Reports (99)]", "score": 10}], BATCH_ONE
        ),
        _map_response([{"answer": "Gamma [Data: Reports (4)]", "score": 5}], BATCH_TWO),
    ]
    contributing, mode = compute_contributing_context(
        responses, _records(), context_chunks=[BATCH_ONE, BATCH_TWO]
    )
    assert mode == "batch"
    assert _ids(contributing) == ["1", "2", "4"]


def test_all_zero_scores_return_full_context() -> None:
    responses = [
        _map_response([{"answer": "", "score": 0}], BATCH_ONE),
        _map_response([{"answer": "", "score": 0}], BATCH_TWO),
    ]
    contributing, mode = compute_contributing_context(
        responses, _records(), context_chunks=[BATCH_ONE, BATCH_TWO]
    )
    assert mode == "all"
    assert _ids(contributing) == ["1", "2", "3", "4"]


def test_no_citable_surviving_points_return_full_context() -> None:
    responses = [
        _map_response([{"answer": "Uncited point", "score": 10}], BATCH_ONE),
        _map_response([{"answer": "Also uncited", "score": 5}], BATCH_TWO),
    ]
    contributing, mode = compute_contributing_context(
        responses, _records(), context_chunks=[BATCH_ONE, BATCH_TWO]
    )
    assert mode == "all"
    assert _ids(contributing) == ["1", "2", "3", "4"]


def test_zero_score_citations_are_ignored() -> None:
    responses = [
        _map_response(
            [
                {"answer": "Alpha [Data: Reports (1)]", "score": 10},
                {"answer": "Beta [Data: Reports (2)]", "score": 0},
            ],
            BATCH_ONE,
        )
    ]
    contributing, mode = compute_contributing_context(
        responses, _records(), context_chunks=[BATCH_ONE]
    )
    assert mode == "cited"
    assert _ids(contributing) == ["1"]


def test_validation_uses_all_context_ids_without_batch_alignment() -> None:
    responses = [
        _map_response(
            [{"answer": "Anywhere [Data: Reports (4, 99)]", "score": 10}],
            "unparseable",
        )
    ]
    contributing, mode = compute_contributing_context(responses, _records())
    assert mode == "cited"
    assert _ids(contributing) == ["4"]


def test_result_defaults_to_no_attribution() -> None:
    result = GlobalSearchResult(
        response="answer",
        context_data=_records(),
        context_text=[BATCH_ONE],
        map_responses=[],
        reduce_context_data="",
        reduce_context_text="",
        completion_time=0.0,
        llm_calls=0,
        prompt_tokens=0,
        output_tokens=0,
    )
    assert result.contributing_context_data is None
    assert result.attribution_mode == "all"


@pytest.mark.asyncio
async def test_search_populates_contributing_context() -> None:
    payloads = [
        json.dumps({
            "points": [
                {
                    "description": "Alpha [Data: Reports (1)]",
                    "score": 10,
                }
            ]
        }),
        json.dumps({
            "points": [
                {
                    "description": "Gamma [Data: Reports (3)]",
                    "score": 5,
                }
            ]
        }),
    ]
    result = await _engine(payloads).search("query")
    assert result.response == "final answer"
    assert result.attribution_mode == "cited"
    assert result.contributing_context_data is not None
    assert _ids(result.contributing_context_data) == ["1", "3"]


@pytest.mark.asyncio
async def test_stream_search_populates_contributing_context() -> None:
    payloads = [
        json.dumps({
            "points": [
                {
                    "description": "Alpha [Data: Reports (2)]",
                    "score": 10,
                }
            ]
        }),
        json.dumps({"points": [{"description": "Uncited", "score": 5}]}),
    ]
    engine = _engine(payloads)
    chunks = [chunk async for chunk in engine.stream_search("query")]
    assert chunks == ["final answer"]
    assert engine.attribution_mode == "batch"
    assert engine.contributing_context_data is not None
    assert _ids(engine.contributing_context_data) == ["2", "3", "4"]


def _cited_responses() -> list[SearchResult]:
    return [
        _map_response(
            [{"answer": "Alpha [Data: Reports (1)]", "score": 10}], BATCH_ONE
        ),
        _map_response([{"answer": "Gamma [Data: Reports (3)]", "score": 5}], BATCH_TWO),
    ]


def test_final_citations_take_precedence_over_cited() -> None:
    contributing, mode = compute_contributing_context(
        _cited_responses(),
        _records(),
        context_chunks=[BATCH_ONE, BATCH_TWO],
        final_text="Done [Data: Reports (3)]",
    )
    assert mode == "final"
    assert _ids(contributing) == ["3"]


def test_final_citations_take_precedence_over_batch() -> None:
    responses = [
        _map_response(
            [{"answer": "Alpha [Data: Reports (2)]", "score": 10}], BATCH_ONE
        ),
        _map_response([{"answer": "No citation here", "score": 5}], BATCH_TWO),
    ]
    contributing, mode = compute_contributing_context(
        responses,
        _records(),
        context_chunks=[BATCH_ONE, BATCH_TWO],
        final_text="Done [Data: Reports (4)]",
    )
    assert mode == "final"
    assert _ids(contributing) == ["4"]


def test_final_citations_give_score_ordering() -> None:
    responses = [
        _map_response([{"answer": "Alpha [Data: Reports (1)]", "score": 5}], BATCH_ONE),
        _map_response(
            [{"answer": "Gamma [Data: Reports (3)]", "score": 10}], BATCH_TWO
        ),
    ]
    contributing, mode = compute_contributing_context(
        responses,
        _records(),
        context_chunks=[BATCH_ONE, BATCH_TWO],
        final_text="Done [Data: Reports (1, 3)]",
    )
    assert mode == "final"
    assert _ids(contributing) == ["3", "1"]


def test_invalid_final_citations_fall_back_to_cited() -> None:
    contributing, mode = compute_contributing_context(
        _cited_responses(),
        _records(),
        context_chunks=[BATCH_ONE, BATCH_TWO],
        final_text="Done [Data: Reports (99)]",
    )
    assert mode == "cited"
    assert _ids(contributing) == ["1", "3"]


def test_final_citation_outside_contributing_set_is_dropped() -> None:
    responses = [
        _map_response([{"answer": "Alpha [Data: Reports (1)]", "score": 10}], BATCH_ONE)
    ]
    contributing, mode = compute_contributing_context(
        responses,
        _records(),
        context_chunks=[BATCH_ONE],
        final_text="Done [Data: Reports (2)]",
    )
    assert mode == "cited"
    assert _ids(contributing) == ["1"]


def test_mixed_final_citations_keep_valid_subset() -> None:
    contributing, mode = compute_contributing_context(
        _cited_responses(),
        _records(),
        context_chunks=[BATCH_ONE, BATCH_TWO],
        final_text="Done [Data: Reports (3, 99)]",
    )
    assert mode == "final"
    assert _ids(contributing) == ["3"]


def test_no_final_citations_keep_existing_modes() -> None:
    contributing, mode = compute_contributing_context(
        _cited_responses(),
        _records(),
        context_chunks=[BATCH_ONE, BATCH_TWO],
        final_text="final answer with no citations",
    )
    assert mode == "cited"
    assert _ids(contributing) == ["1", "3"]
    contributing, mode = compute_contributing_context(
        _cited_responses(),
        _records(),
        context_chunks=[BATCH_ONE, BATCH_TWO],
        final_text="",
    )
    assert mode == "cited"
    assert _ids(contributing) == ["1", "3"]


def test_final_citations_do_not_change_all_mode() -> None:
    responses = [
        _map_response([{"answer": "", "score": 0}], BATCH_ONE),
        _map_response([{"answer": "", "score": 0}], BATCH_TWO),
    ]
    contributing, mode = compute_contributing_context(
        responses,
        _records(),
        context_chunks=[BATCH_ONE, BATCH_TWO],
        final_text="Done [Data: Reports (1)]",
    )
    assert mode == "all"
    assert _ids(contributing) == ["1", "2", "3", "4"]


def test_ordering_by_descending_score_with_stable_tiebreak() -> None:
    responses = [
        _map_response(
            [
                {"answer": "Beta [Data: Reports (2)]", "score": 5},
                {"answer": "Alpha [Data: Reports (1)]", "score": 10},
            ],
            BATCH_ONE,
        ),
        _map_response(
            [
                {"answer": "Delta [Data: Reports (4)]", "score": 10},
                {"answer": "Gamma [Data: Reports (3)]", "score": 1},
            ],
            BATCH_TWO,
        ),
    ]
    contributing, mode = compute_contributing_context(
        responses, _records(), context_chunks=[BATCH_ONE, BATCH_TWO]
    )
    assert mode == "cited"
    assert _ids(contributing) == ["1", "4", "2", "3"]


def test_ordering_uses_max_score_per_report() -> None:
    responses = [
        _map_response(
            [
                {"answer": "Alpha [Data: Reports (1)]", "score": 3},
                {"answer": "Alpha [Data: Reports (1)]", "score": 8},
                {"answer": "Beta [Data: Reports (2)]", "score": 10},
            ],
            BATCH_ONE,
        ),
        _map_response([{"answer": "Gamma [Data: Reports (3)]", "score": 8}], BATCH_TWO),
    ]
    contributing, mode = compute_contributing_context(
        responses, _records(), context_chunks=[BATCH_ONE, BATCH_TWO]
    )
    assert mode == "cited"
    assert _ids(contributing) == ["2", "1", "3"]


def test_ordering_batch_fallback_reports_take_point_score() -> None:
    responses = [
        _map_response([{"answer": "Alpha [Data: Reports (1)]", "score": 5}], BATCH_ONE),
        _map_response([{"answer": "No citation here", "score": 10}], BATCH_TWO),
    ]
    contributing, mode = compute_contributing_context(
        responses, _records(), context_chunks=[BATCH_ONE, BATCH_TWO]
    )
    assert mode == "batch"
    assert _ids(contributing) == ["3", "4", "1"]


def test_filter_orders_unscored_reports_last_in_original_order() -> None:
    filtered = _filter_context_records(_records(), {1, 2, 3, 4}, {3: 10.0})
    assert _ids(filtered) == ["3", "1", "2", "4"]


def test_all_mode_keeps_original_order() -> None:
    responses = [
        _map_response([{"answer": "Uncited point", "score": 1}], BATCH_ONE),
        _map_response([{"answer": "Also uncited", "score": 10}], BATCH_TWO),
    ]
    contributing, mode = compute_contributing_context(
        responses, _records(), context_chunks=[BATCH_ONE, BATCH_TWO]
    )
    assert mode == "all"
    assert _ids(contributing) == ["1", "2", "3", "4"]


@pytest.mark.asyncio
async def test_search_final_citations_take_precedence() -> None:
    payloads = [
        json.dumps({
            "points": [{"description": "Alpha [Data: Reports (1)]", "score": 10}]
        }),
        json.dumps({
            "points": [{"description": "Gamma [Data: Reports (3)]", "score": 5}]
        }),
    ]
    final_text = "Done [Data: Reports (3)]"
    result = await _engine(payloads, final_parts=[final_text]).search("query")
    assert result.response == final_text
    assert result.attribution_mode == "final"
    assert result.contributing_context_data is not None
    assert _ids(result.contributing_context_data) == ["3"]


@pytest.mark.asyncio
async def test_search_invalid_final_citations_fall_back_to_cited() -> None:
    payloads = [
        json.dumps({
            "points": [{"description": "Alpha [Data: Reports (1)]", "score": 10}]
        }),
        json.dumps({
            "points": [{"description": "Gamma [Data: Reports (3)]", "score": 5}]
        }),
    ]
    result = await _engine(payloads, final_parts=["Done [Data: Reports (99)]"]).search(
        "query"
    )
    assert result.attribution_mode == "cited"
    assert result.contributing_context_data is not None
    assert _ids(result.contributing_context_data) == ["1", "3"]


@pytest.mark.asyncio
async def test_stream_search_final_citations_from_accumulated_text() -> None:
    payloads = [
        json.dumps({
            "points": [{"description": "Alpha [Data: Reports (2)]", "score": 10}]
        }),
        json.dumps({"points": [{"description": "Uncited", "score": 5}]}),
    ]
    engine = _engine(
        payloads,
        final_parts=["Done [Data: Reports (", "2)]"],
    )
    chunks = [chunk async for chunk in engine.stream_search("query")]
    assert "".join(chunks) == "Done [Data: Reports (2)]"
    assert engine.attribution_mode == "final"
    assert engine.contributing_context_data is not None
    assert _ids(engine.contributing_context_data) == ["2"]
