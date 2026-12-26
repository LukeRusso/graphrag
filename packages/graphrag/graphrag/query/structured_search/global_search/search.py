# Copyright (c) 2024 Microsoft Corporation.
# Licensed under the MIT License

"""The GlobalSearch Implementation."""

import asyncio
import csv
import io
import json
import logging
import re
import time
from collections.abc import AsyncGenerator, AsyncIterator
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

import pandas as pd
from graphrag_llm.tokenizer import Tokenizer
from graphrag_llm.utils import (
    CompletionMessagesBuilder,
    gather_completion_response_async,
)

from graphrag.callbacks.query_callbacks import QueryCallbacks
from graphrag.prompts.query.global_search_knowledge_system_prompt import (
    GENERAL_KNOWLEDGE_INSTRUCTION,
)
from graphrag.prompts.query.global_search_map_system_prompt import (
    MAP_SYSTEM_PROMPT,
)
from graphrag.prompts.query.global_search_reduce_system_prompt import (
    NO_DATA_ANSWER,
    REDUCE_SYSTEM_PROMPT,
)
from graphrag.query.context_builder.builders import GlobalContextBuilder
from graphrag.query.context_builder.conversation_history import (
    ConversationHistory,
)
from graphrag.query.llm.text_utils import try_parse_json_object
from graphrag.query.structured_search.base import (
    BaseSearch,
    SearchResult,
    bounded_stream_texts,
    effective_completion_timeout,
)

if TYPE_CHECKING:
    from graphrag_llm.completion import LLMCompletion
    from graphrag_llm.types import LLMCompletionChunk

logger = logging.getLogger(__name__)

_CITATION_RE = re.compile(r"\[Data:\s*Reports\s*\(([^)]*)\)\]")


def _report_id(value: Any) -> int | None:
    """Return a report id as an int, or None when it is not numeric."""
    try:
        return int(str(value).strip())
    except (TypeError, ValueError):
        try:
            numeric = float(str(value).strip())
        except (TypeError, ValueError):
            return None
        return int(numeric) if numeric.is_integer() else None


def _parse_citation_ids(answer: Any) -> set[int]:
    """Extract report ids cited as [Data: Reports (...)] in a map point."""
    if not isinstance(answer, str):
        return set()
    ids: set[int] = set()
    for match in _CITATION_RE.finditer(answer):
        for token in match.group(1).split(","):
            token = token.strip()
            if token.startswith("+"):
                continue
            leading = re.match(r"\d+", token)
            if leading:
                ids.add(int(leading.group()))
    return ids


def _batch_report_ids(batch_text: str) -> set[int]:
    """Extract report ids from one batch of report context text."""
    ids: set[int] = set()
    in_table = False
    for row in csv.reader(io.StringIO(batch_text), delimiter="|"):
        if not row:
            continue
        cells = [cell.strip() for cell in row]
        if cells[0] == "id" and len(cells) > 1 and cells[1] == "title":
            in_table = True
            continue
        if in_table:
            report_id = _report_id(cells[0])
            if report_id is not None:
                ids.add(report_id)
    return ids


def _context_report_ids(context_records: dict[str, pd.DataFrame]) -> set[int]:
    """Collect every report id present in the context records."""
    ids: set[int] = set()
    for frame in context_records.values():
        if "id" not in frame.columns:
            continue
        for value in frame["id"]:
            report_id = _report_id(value)
            if report_id is not None:
                ids.add(report_id)
    return ids


def _filter_context_records(
    context_records: dict[str, pd.DataFrame],
    report_ids: set[int],
    report_scores: dict[int, float] | None = None,
) -> dict[str, pd.DataFrame]:
    """Filter context records to the given report ids, keeping other frames unchanged.

    When report scores are given, rows are ordered by descending score;
    rows without a score keep their original relative order at the end.
    """
    filtered: dict[str, pd.DataFrame] = {}
    for name, frame in context_records.items():
        if "id" not in frame.columns:
            filtered[name] = frame
            continue
        mask = frame["id"].apply(lambda value: _report_id(value) in report_ids)
        filtered_frame = frame[mask].copy()
        if report_scores:
            scores = [
                report_scores.get(_report_id(value)) for value in filtered_frame["id"]
            ]
            order = sorted(
                range(len(scores)),
                key=lambda position: (
                    scores[position] is None,
                    -(scores[position] or 0.0),
                    position,
                ),
            )
            filtered_frame = filtered_frame.iloc[order]
        filtered[name] = filtered_frame
    return filtered


def compute_contributing_context(
    map_responses: list[SearchResult],
    context_records: dict[str, pd.DataFrame],
    context_chunks: str | list[str] | None = None,
    batch_report_ids: list[set[int]] | None = None,
    final_text: str | None = None,
) -> tuple[dict[str, pd.DataFrame], str]:
    """Attribute contributing reports from map-point citations.

    A surviving point (score > 0) contributes its valid cited report ids,
    validated against its own batch when batch alignment is available and
    against all context report ids otherwise. A surviving point with no
    valid citation contributes its whole batch instead. When final_text
    cites reports within that contributing set, only those reports are
    kept. Returns the filtered context records and the attribution mode:
    "final" when the final answer cited contributing reports, else
    "cited" when every surviving point was cited, "batch" when any
    fallback was used, or "all" when no point was citable. Contributing
    reports are ordered by descending maximum point score, except in
    "all" mode, which keeps the original order.
    """
    batch_ids: dict[int, set[int]] = {}
    if batch_report_ids is not None:
        batch_ids = dict(enumerate(batch_report_ids))
    elif context_chunks is not None:
        chunks = [context_chunks] if isinstance(context_chunks, str) else context_chunks
        batch_ids = {
            index: _batch_report_ids(chunk)
            for index, chunk in enumerate(chunks)
            if isinstance(chunk, str)
        }
    else:
        for index, response in enumerate(map_responses):
            batch_text = response.context_text
            if not isinstance(batch_text, str):
                batch_text = response.context_data
            if isinstance(batch_text, str):
                batch_ids[index] = _batch_report_ids(batch_text)

    all_ids = _context_report_ids(context_records)
    contributing_ids: set[int] = set()
    report_scores: dict[int, float] = {}
    surviving = 0
    cited_points = 0
    fallback_used = False

    for index, response in enumerate(map_responses):
        if not isinstance(response.response, list):
            continue
        allowed_ids = batch_ids.get(index) or all_ids
        for element in response.response:
            if not isinstance(element, dict) or "score" not in element:
                continue
            try:
                score = float(element["score"])
            except (TypeError, ValueError):
                continue
            if score <= 0:
                continue
            surviving += 1
            answer = element.get("answer", element.get("description"))
            valid_ids = _parse_citation_ids(answer) & allowed_ids
            if valid_ids:
                cited_points += 1
                contributing_ids.update(valid_ids)
                for report_id in valid_ids:
                    report_scores[report_id] = max(
                        report_scores.get(report_id, 0.0), score
                    )
            else:
                fallback_used = True
                contributing_ids.update(allowed_ids)
                for report_id in allowed_ids:
                    report_scores[report_id] = max(
                        report_scores.get(report_id, 0.0), score
                    )

    if surviving == 0 or cited_points == 0:
        return dict(context_records), "all"
    final_ids = _parse_citation_ids(final_text) & contributing_ids
    if final_ids:
        return (
            _filter_context_records(context_records, final_ids, report_scores),
            "final",
        )
    mode = "batch" if fallback_used else "cited"
    return (
        _filter_context_records(context_records, contributing_ids, report_scores),
        mode,
    )


@dataclass(kw_only=True)
class GlobalSearchResult(SearchResult):
    """A GlobalSearch result."""

    map_responses: list[SearchResult]
    reduce_context_data: str | list[pd.DataFrame] | dict[str, pd.DataFrame]
    reduce_context_text: str | list[str] | dict[str, str]
    contributing_context_data: dict[str, pd.DataFrame] | None = None
    attribution_mode: str = "all"
    phase_elapsed_s: dict[str, float] = field(default_factory=dict)


class GlobalSearch(BaseSearch[GlobalContextBuilder]):
    """Search orchestration for global search mode."""

    def __init__(
        self,
        model: "LLMCompletion",
        context_builder: GlobalContextBuilder,
        tokenizer: Tokenizer | None = None,
        map_system_prompt: str | None = None,
        reduce_system_prompt: str | None = None,
        response_type: str = "multiple paragraphs",
        allow_general_knowledge: bool = False,
        general_knowledge_inclusion_prompt: str | None = None,
        json_mode: bool = True,
        callbacks: list[QueryCallbacks] | None = None,
        max_data_tokens: int = 8000,
        map_llm_params: dict[str, Any] | None = None,
        reduce_llm_params: dict[str, Any] | None = None,
        map_max_length: int = 1000,
        reduce_max_length: int = 2000,
        context_builder_params: dict[str, Any] | None = None,
        concurrent_coroutines: int = 32,
    ):
        super().__init__(
            model=model,
            context_builder=context_builder,
            tokenizer=tokenizer,
            context_builder_params=context_builder_params,
        )
        self.map_system_prompt = map_system_prompt or MAP_SYSTEM_PROMPT
        self.reduce_system_prompt = reduce_system_prompt or REDUCE_SYSTEM_PROMPT
        self.response_type = response_type
        self.allow_general_knowledge = allow_general_knowledge
        self.general_knowledge_inclusion_prompt = (
            general_knowledge_inclusion_prompt or GENERAL_KNOWLEDGE_INSTRUCTION
        )
        self.callbacks = callbacks or []
        self.max_data_tokens = max_data_tokens

        self.map_llm_params = map_llm_params if map_llm_params else {}
        self.reduce_llm_params = reduce_llm_params if reduce_llm_params else {}
        if json_mode:
            self.map_llm_params["response_format_json_object"] = True
        else:
            # remove response_format key if json_mode is False
            self.map_llm_params.pop("response_format", None)
        self.map_max_length = map_max_length
        self.reduce_max_length = reduce_max_length

        self.semaphore = asyncio.Semaphore(concurrent_coroutines)
        self.contributing_context_data: dict[str, pd.DataFrame] | None = None
        self.attribution_mode: str = "all"
        self.phase_elapsed_s: dict[str, float] = {}

    async def stream_search(
        self,
        query: str,
        conversation_history: ConversationHistory | None = None,
    ) -> AsyncGenerator[str, None]:
        """Stream the global search response."""
        phase_elapsed_s: dict[str, float] = {}
        self.phase_elapsed_s = phase_elapsed_s
        phase_start = time.time()
        context_result = await self.context_builder.build_context(
            query=query,
            conversation_history=conversation_history,
            **self.context_builder_params,
        )
        phase_elapsed_s["build_context"] = time.time() - phase_start
        for callback in self.callbacks:
            callback.on_map_response_start(context_result.context_chunks)  # type: ignore

        phase_start = time.time()
        map_responses = await asyncio.gather(*[
            self._map_response_single_batch(
                context_data=data,
                query=query,
                max_length=self.map_max_length,
                **self.map_llm_params,
            )
            for data in context_result.context_chunks
        ])
        phase_elapsed_s["map"] = time.time() - phase_start

        for callback in self.callbacks:
            callback.on_map_response_end(map_responses)  # type: ignore
            callback.on_context(context_result.context_records)

        final_text_parts: list[str] = []
        reduce_elapsed = 0.0
        segment_start = time.time()
        async for response in self._stream_reduce_response(
            map_responses=map_responses,  # type: ignore
            query=query,
            max_length=self.reduce_max_length,
            model_parameters=self.reduce_llm_params,
        ):
            reduce_elapsed += time.time() - segment_start
            final_text_parts.append(response)
            yield response
            segment_start = time.time()
        reduce_elapsed += time.time() - segment_start
        phase_elapsed_s["reduce"] = reduce_elapsed

        (
            self.contributing_context_data,
            self.attribution_mode,
        ) = compute_contributing_context(
            map_responses=map_responses,  # type: ignore
            context_records=context_result.context_records,
            context_chunks=context_result.context_chunks,
            final_text="".join(final_text_parts),
        )

    async def search(
        self,
        query: str,
        conversation_history: ConversationHistory | None = None,
        **kwargs: Any,
    ) -> GlobalSearchResult:
        """
        Perform a global search.

        Global search mode includes two steps:

        - Step 1: Run parallel LLM calls on communities' short summaries to generate answer for each batch
        - Step 2: Combine the answers from step 2 to generate the final answer
        """
        # Step 1: Generate answers for each batch of community short summaries
        llm_calls, prompt_tokens, output_tokens = {}, {}, {}

        start_time = time.time()
        phase_elapsed_s: dict[str, float] = {}
        phase_start = time.time()
        context_result = await self.context_builder.build_context(
            query=query,
            conversation_history=conversation_history,
            **self.context_builder_params,
        )
        phase_elapsed_s["build_context"] = time.time() - phase_start
        llm_calls["build_context"] = context_result.llm_calls
        prompt_tokens["build_context"] = context_result.prompt_tokens
        output_tokens["build_context"] = context_result.output_tokens

        for callback in self.callbacks:
            callback.on_map_response_start(context_result.context_chunks)  # type: ignore

        phase_start = time.time()
        map_responses = await asyncio.gather(*[
            self._map_response_single_batch(
                context_data=data,
                query=query,
                max_length=self.map_max_length,
                **self.map_llm_params,
            )
            for data in context_result.context_chunks
        ])
        phase_elapsed_s["map"] = time.time() - phase_start

        for callback in self.callbacks:
            callback.on_map_response_end(map_responses)
            callback.on_context(context_result.context_records)

        llm_calls["map"] = sum(response.llm_calls for response in map_responses)
        prompt_tokens["map"] = sum(response.prompt_tokens for response in map_responses)
        output_tokens["map"] = sum(response.output_tokens for response in map_responses)

        # Step 2: Combine the intermediate answers from step 2 to generate the final answer
        phase_start = time.time()
        reduce_response = await self._reduce_response(
            map_responses=map_responses,
            query=query,
            **self.reduce_llm_params,
        )
        phase_elapsed_s["reduce"] = time.time() - phase_start
        llm_calls["reduce"] = reduce_response.llm_calls
        prompt_tokens["reduce"] = reduce_response.prompt_tokens
        output_tokens["reduce"] = reduce_response.output_tokens

        contributing_context_data, attribution_mode = compute_contributing_context(
            map_responses=map_responses,
            context_records=context_result.context_records,
            context_chunks=context_result.context_chunks,
            final_text=reduce_response.response
            if isinstance(reduce_response.response, str)
            else None,
        )
        self.contributing_context_data = contributing_context_data
        self.attribution_mode = attribution_mode
        self.phase_elapsed_s = phase_elapsed_s

        return GlobalSearchResult(
            response=reduce_response.response,
            context_data=context_result.context_records,
            context_text=context_result.context_chunks,
            map_responses=map_responses,
            reduce_context_data=reduce_response.context_data,
            reduce_context_text=reduce_response.context_text,
            contributing_context_data=contributing_context_data,
            attribution_mode=attribution_mode,
            completion_time=time.time() - start_time,
            llm_calls=sum(llm_calls.values()),
            prompt_tokens=sum(prompt_tokens.values()),
            output_tokens=sum(output_tokens.values()),
            llm_calls_categories=llm_calls,
            prompt_tokens_categories=prompt_tokens,
            output_tokens_categories=output_tokens,
            phase_elapsed_s=phase_elapsed_s,
        )

    async def _map_response_single_batch(
        self,
        context_data: str,
        query: str,
        max_length: int,
        **llm_kwargs,
    ) -> SearchResult:
        """Generate answer for a single chunk of community reports."""
        start_time = time.time()
        search_prompt = ""
        try:
            search_prompt = self.map_system_prompt.format(
                context_data=context_data, max_length=max_length
            )

            messages_builder = (
                CompletionMessagesBuilder()
                .add_system_message(search_prompt)
                .add_user_message(query)
            )

            async with self.semaphore:

                async def fetch_response() -> str:
                    model_response = await self.model.completion_async(
                        messages=messages_builder.build(),
                        response_format_json_object=True,
                        **llm_kwargs,
                    )
                    return await gather_completion_response_async(model_response)

                search_response = await asyncio.wait_for(
                    fetch_response(),
                    effective_completion_timeout(self.model, llm_kwargs),
                )
                logger.debug("Map response: %s", search_response)
            try:
                # parse search response json
                processed_response = self._parse_search_response(search_response)
            except ValueError:
                logger.warning(
                    "Warning: Error parsing search response json - skipping this batch"
                )
                processed_response = []

            return SearchResult(
                response=processed_response,
                context_data=context_data,
                context_text=context_data,
                completion_time=time.time() - start_time,
                llm_calls=1,
                prompt_tokens=len(self.tokenizer.encode(search_prompt)),
                output_tokens=len(self.tokenizer.encode(search_response)),
            )

        except Exception:
            logger.exception("Exception in _map_response_single_batch")
            return SearchResult(
                response=[{"answer": "", "score": 0}],
                context_data=context_data,
                context_text=context_data,
                completion_time=time.time() - start_time,
                llm_calls=1,
                prompt_tokens=len(self.tokenizer.encode(search_prompt)),
                output_tokens=0,
            )

    def _parse_search_response(self, search_response: str) -> list[dict[str, Any]]:
        """Parse the search response json and return a list of key points.

        Parameters
        ----------
        search_response: str
            The search response json string

        Returns
        -------
        list[dict[str, Any]]
            A list of key points, each key point is a dictionary with "answer" and "score" keys
        """
        search_response, j = try_parse_json_object(search_response)
        if j == {}:
            return [{"answer": "", "score": 0}]

        parsed_elements = json.loads(search_response).get("points")
        if not parsed_elements or not isinstance(parsed_elements, list):
            return [{"answer": "", "score": 0}]

        return [
            {
                "answer": element["description"],
                "score": int(element["score"]),
            }
            for element in parsed_elements
            if "description" in element and "score" in element
        ]

    async def _reduce_response(
        self,
        map_responses: list[SearchResult],
        query: str,
        **llm_kwargs,
    ) -> SearchResult:
        """Combine all intermediate responses from single batches into a final answer to the user query."""
        text_data = ""
        search_prompt = ""
        start_time = time.time()
        try:
            # collect all key points into a single list to prepare for sorting
            key_points = []
            for index, response in enumerate(map_responses):
                if not isinstance(response.response, list):
                    continue
                for element in response.response:
                    if not isinstance(element, dict):
                        continue
                    if "answer" not in element or "score" not in element:
                        continue
                    key_points.append({
                        "analyst": index,
                        "answer": element["answer"],
                        "score": element["score"],
                    })

            # filter response with score = 0 and rank responses by descending order of score
            filtered_key_points = [
                point
                for point in key_points
                if point["score"] > 0  # type: ignore
            ]

            if len(filtered_key_points) == 0 and not self.allow_general_knowledge:
                # return no data answer if no key points are found
                logger.warning(
                    "Warning: All map responses have score 0 (i.e., no relevant information found from the dataset), returning a canned 'I do not know' answer. You can try enabling `allow_general_knowledge` to encourage the LLM to incorporate relevant general knowledge, at the risk of increasing hallucinations."
                )
                return SearchResult(
                    response=NO_DATA_ANSWER,
                    context_data="",
                    context_text="",
                    completion_time=time.time() - start_time,
                    llm_calls=0,
                    prompt_tokens=0,
                    output_tokens=0,
                )

            filtered_key_points = sorted(
                filtered_key_points,
                key=lambda x: x["score"],  # type: ignore
                reverse=True,  # type: ignore
            )

            data = []
            total_tokens = 0
            for point in filtered_key_points:
                formatted_response_data = []
                formatted_response_data.append(
                    f"----Analyst {point['analyst'] + 1}----"
                )
                formatted_response_data.append(
                    f"Importance Score: {point['score']}"  # type: ignore
                )
                formatted_response_data.append(point["answer"])  # type: ignore
                formatted_response_text = "\n".join(formatted_response_data)
                if (
                    total_tokens + len(self.tokenizer.encode(formatted_response_text))
                    > self.max_data_tokens
                ):
                    break
                data.append(formatted_response_text)
                total_tokens += len(self.tokenizer.encode(formatted_response_text))
            text_data = "\n\n".join(data)

            search_prompt = self.reduce_system_prompt.format(
                report_data=text_data,
                response_type=self.response_type,
                max_length=self.reduce_max_length,
            )
            if self.allow_general_knowledge:
                search_prompt += "\n" + self.general_knowledge_inclusion_prompt

            messages_builder = (
                CompletionMessagesBuilder()
                .add_system_message(search_prompt)
                .add_user_message(query)
            )

            search_response = ""

            response_search: AsyncIterator[
                LLMCompletionChunk
            ] = await self.model.completion_async(
                messages=messages_builder.build(),
                stream=True,
                **llm_kwargs,
            )  # type: ignore

            async for response_text in bounded_stream_texts(
                response_search, self.model, llm_kwargs
            ):
                search_response += response_text
                for callback in self.callbacks:
                    callback.on_llm_new_token(response_text)

            return SearchResult(
                response=search_response,
                context_data=text_data,
                context_text=text_data,
                completion_time=time.time() - start_time,
                llm_calls=1,
                prompt_tokens=len(self.tokenizer.encode(search_prompt)),
                output_tokens=len(self.tokenizer.encode(search_response)),
            )
        except TimeoutError:
            raise
        except Exception:
            logger.exception("Exception in reduce_response")
            return SearchResult(
                response="",
                context_data=text_data,
                context_text=text_data,
                completion_time=time.time() - start_time,
                llm_calls=1,
                prompt_tokens=len(self.tokenizer.encode(search_prompt)),
                output_tokens=0,
            )

    async def _stream_reduce_response(
        self,
        map_responses: list[SearchResult],
        query: str,
        max_length: int,
        **llm_kwargs,
    ) -> AsyncGenerator[str, None]:
        # collect all key points into a single list to prepare for sorting
        key_points = []
        for index, response in enumerate(map_responses):
            if not isinstance(response.response, list):
                continue
            for element in response.response:
                if not isinstance(element, dict):
                    continue
                if "answer" not in element or "score" not in element:
                    continue
                key_points.append({
                    "analyst": index,
                    "answer": element["answer"],
                    "score": element["score"],
                })

        # filter response with score = 0 and rank responses by descending order of score
        filtered_key_points = [
            point
            for point in key_points
            if point["score"] > 0  # type: ignore
        ]

        if len(filtered_key_points) == 0 and not self.allow_general_knowledge:
            # return no data answer if no key points are found
            logger.warning(
                "Warning: All map responses have score 0 (i.e., no relevant information found from the dataset), returning a canned 'I do not know' answer. You can try enabling `allow_general_knowledge` to encourage the LLM to incorporate relevant general knowledge, at the risk of increasing hallucinations."
            )
            yield NO_DATA_ANSWER
            return

        filtered_key_points = sorted(
            filtered_key_points,
            key=lambda x: x["score"],  # type: ignore
            reverse=True,  # type: ignore
        )

        data = []
        total_tokens = 0
        for point in filtered_key_points:
            formatted_response_data = [
                f"----Analyst {point['analyst'] + 1}----",
                f"Importance Score: {point['score']}",
                point["answer"],
            ]
            formatted_response_text = "\n".join(formatted_response_data)
            if (
                total_tokens + len(self.tokenizer.encode(formatted_response_text))
                > self.max_data_tokens
            ):
                break
            data.append(formatted_response_text)
            total_tokens += len(self.tokenizer.encode(formatted_response_text))
        text_data = "\n\n".join(data)

        search_prompt = self.reduce_system_prompt.format(
            report_data=text_data,
            response_type=self.response_type,
            max_length=max_length,
        )
        if self.allow_general_knowledge:
            search_prompt += "\n" + self.general_knowledge_inclusion_prompt

        messages_builder = (
            CompletionMessagesBuilder()
            .add_system_message(search_prompt)
            .add_user_message(query)
        )

        try:
            reduce_params = llm_kwargs.get("model_parameters", {})
            response_search: AsyncIterator[
                LLMCompletionChunk
            ] = await self.model.completion_async(
                messages=messages_builder.build(),
                stream=True,
                **reduce_params,
            )  # type: ignore

            async for response_text in bounded_stream_texts(
                response_search, self.model, reduce_params
            ):
                for callback in self.callbacks:
                    callback.on_llm_new_token(response_text)
                yield response_text
        except TimeoutError:
            raise
        except Exception:
            logger.exception("Exception in _stream_reduce_response")
            yield NO_DATA_ANSWER
