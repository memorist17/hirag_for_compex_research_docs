#!/usr/bin/env python3
"""
document.pdfから生成したJSONLをHiRAGに投入し、階層グラフを構築するスクリプト。
"""
from __future__ import annotations

import argparse
import asyncio
import json
import os
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import yaml
from dotenv import load_dotenv
from openai import AsyncOpenAI
from openai import error as openai_errors
from tqdm import tqdm

from hirag import HiRAG
from hirag.base import BaseKVStorage
from hirag._utils import compute_args_hash, wrap_embedding_func_with_attrs


def expand_env_vars(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {k: expand_env_vars(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [expand_env_vars(v) for v in obj]
    if isinstance(obj, str):
        return os.path.expandvars(obj)
    return obj


def load_config(config_path: Path) -> Dict[str, Any]:
    with config_path.open("r", encoding="utf-8") as f:
        raw = yaml.safe_load(f)
    return expand_env_vars(raw)


def load_documents(
    jsonl_path: Path, start: int = 0, count: int | None = None
) -> Tuple[List[str], List[str], int]:
    documents: List[str] = []
    document_ids: List[str] = []
    processed = 0
    with jsonl_path.open("r", encoding="utf-8") as f:
        iterator = enumerate(f, start=1)
        for index, line in tqdm(iterator, desc="文書ロード", unit="doc"):
            payload = json.loads(line)
            if index - 1 < start:
                continue
            document_ids.append(payload.get("doc_id", f"doc-{index:04d}"))
            documents.append(payload["content"])
            processed += 1
            if count is not None and len(documents) >= count:
                break
    return documents, document_ids, processed


class AsyncRateLimiter:
    """Ensure a minimum interval between async operations."""

    def __init__(self, min_interval: float):
        self._min_interval = max(min_interval, 0.0)
        self._lock = asyncio.Lock()
        self._last_ts = 0.0

    async def wait(self) -> None:
        if self._min_interval <= 0:
            return
        async with self._lock:
            now = time.monotonic()
            wait_for = self._last_ts + self._min_interval - now
            if wait_for > 0:
                await asyncio.sleep(wait_for)
            self._last_ts = time.monotonic()


def build_openai_functions(
    config: Dict[str, Any],
    min_embed_interval: float,
    min_chat_interval: float,
    max_retries: int,
    retry_backoff: float,
):
    openai_cfg = config["openai"]
    model_params = config["model_params"]
    raw_api_key = openai_cfg.get("api_key")
    api_key = None
    if raw_api_key and not raw_api_key.strip().startswith("${"):
        api_key = raw_api_key
    if api_key is None:
        api_key = os.environ.get("OPENAI_API_KEY")
    if not api_key:
        raise RuntimeError("OPENAI_API_KEY が設定されていないため、OpenAI APIを利用できません。")

    base_url = openai_cfg.get("base_url") or "https://api.openai.com/v1"
    client = AsyncOpenAI(api_key=api_key, base_url=base_url)
    embed_rate_limiter = AsyncRateLimiter(min_embed_interval)
    chat_rate_limiter = AsyncRateLimiter(min_chat_interval)

    async def _with_retry(coro_factory):
        delay = retry_backoff
        for attempt in range(max_retries):
            try:
                return await coro_factory()
            except (openai_errors.RateLimitError, openai_errors.ServiceUnavailableError) as exc:
                if attempt == max_retries - 1:
                    raise
                await asyncio.sleep(delay)
                delay *= 2
            except openai_errors.PermissionDeniedError as exc:
                # Some PermissionDenied refer to rate limiting ("Please reduce your request rate.")
                message = getattr(exc, "user_message", "") or str(exc)
                if "rate" in message.lower() and attempt < max_retries - 1:
                    await asyncio.sleep(delay)
                    delay *= 2
                    continue
                raise

    async def _embedding_request(texts: list[str]):
        await embed_rate_limiter.wait()
        return await client.embeddings.create(
            model=openai_cfg["embedding_model"], input=texts, encoding_format="float"
        )

    @wrap_embedding_func_with_attrs(
        embedding_dim=model_params["openai_embedding_dim"],
        max_token_size=model_params["max_token_size"],
    )
    async def embedding(texts: list[str]) -> np.ndarray:
        response = await _with_retry(lambda: _embedding_request(texts))
        return np.array([dp.embedding for dp in response.data])

    async def _chat_request(messages: list[dict[str, str]], **kwargs):
        await chat_rate_limiter.wait()
        return await client.chat.completions.create(
            model=openai_cfg["model"], messages=messages, **kwargs
        )

    async def chat_completion(
        prompt: str,
        system_prompt: str | None = None,
        history_messages: list[dict[str, str]] | None = None,
        **kwargs,
    ) -> str:
        if history_messages is None:
            history_messages = []
        hashing_kv: BaseKVStorage | None = kwargs.pop("hashing_kv", None)
        messages = []
        if system_prompt:
            messages.append({"role": "system", "content": system_prompt})
        messages.extend(history_messages)
        messages.append({"role": "user", "content": prompt})

        if hashing_kv is not None:
            args_hash = compute_args_hash(openai_cfg["model"], messages)
            cached = await hashing_kv.get_by_id(args_hash)
            if cached is not None:
                return cached["return"]

        response = await _with_retry(lambda: _chat_request(messages, **kwargs))
        content = response.choices[0].message.content

        if hashing_kv is not None:
            args_hash = compute_args_hash(openai_cfg["model"], messages)
            await hashing_kv.upsert({args_hash: {"return": content, "model": openai_cfg["model"]}})

        return content

    return embedding, chat_completion


def build_summary(
    graph: HiRAG,
    doc_ids: List[str],
    working_dir: Path,
    batch_start: int,
    processed_count: int,
) -> Dict[str, Any]:
    kg = graph.chunk_entity_relation_graph._graph  # type: ignore[attr-defined]
    summary = {
        "documents": len(doc_ids),
        "document_ids": doc_ids,
        "nodes": kg.number_of_nodes(),
        "edges": kg.number_of_edges(),
        "batch_start": batch_start,
        "processed_in_batch": processed_count,
    }
    summary_path = working_dir / "summary.json"
    summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    return summary


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="HiRAGでdocument.pdfの階層グラフを構築する")
    parser.add_argument("--config", type=Path, default=Path("hirag_local.yaml"), help="設定ファイルパス")
    parser.add_argument(
        "--jsonl",
        type=Path,
        default=None,
        help="入力JSONLを明示指定する場合のパス",
    )
    parser.add_argument("--limit", type=int, default=None, help="読み込む文書数の上限（デバッグ用）")
    parser.add_argument("--force-reindex", action="store_true", help="既存の作業ディレクトリを空にする")
    parser.add_argument(
        "--env",
        type=Path,
        default=Path(".env"),
        help=".envファイルのパス（APIキーなどの環境変数を読み込む）",
    )
    parser.add_argument(
        "--start",
        type=int,
        default=0,
        help="入力JSONLの先頭からスキップするドキュメント数（0起点）。分割処理に利用。",
    )
    parser.add_argument(
        "--count",
        type=int,
        default=None,
        help="今回処理するドキュメント数。未指定の場合は --start 以降をすべて処理。",
    )
    parser.add_argument(
        "--min-embed-interval",
        type=float,
        default=None,
        help="埋め込みAPI呼出し間の最小インターバル（秒）。未指定の場合は設定ファイルの値を利用。",
    )
    parser.add_argument(
        "--min-chat-interval",
        type=float,
        default=None,
        help="チャット補完API呼出し間の最小インターバル（秒）。未指定の場合は設定ファイルの値を利用。",
    )
    parser.add_argument(
        "--max-retries",
        type=int,
        default=None,
        help="API呼出し失敗時の最大リトライ回数。未指定の場合は設定ファイルの値を利用。",
    )
    parser.add_argument(
        "--retry-backoff",
        type=float,
        default=None,
        help="リトライ時の初期バックオフ秒数（指数的に増加）。未指定の場合は設定ファイルの値を利用。",
    )
    return parser.parse_args()


def ensure_clean_dir(path: Path, force: bool) -> None:
    if not path.exists():
        path.mkdir(parents=True, exist_ok=True)
        return
    if force:
        for child in path.iterdir():
            if child.is_dir():
                ensure_clean_dir(child, force=True)
                child.rmdir()
            else:
                child.unlink()


def main() -> None:
    args = parse_args()
    env_path = args.env.expanduser().resolve()
    if env_path.exists():
        load_dotenv(dotenv_path=env_path)
    config_path = args.config.expanduser().resolve()
    config = load_config(config_path)

    dataset_jsonl = args.jsonl or Path(config["hirag"]["dataset_jsonl"])
    dataset_jsonl = dataset_jsonl.expanduser().resolve()
    if not dataset_jsonl.exists():
        raise FileNotFoundError(f"データセットが見つかりません: {dataset_jsonl}")

    documents, doc_ids, processed_count = load_documents(
        dataset_jsonl, start=args.start, count=args.count
    )
    if not documents:
        raise RuntimeError(
            "投入できる文書がありません。--start / --count の指定内容を確認してください。"
        )

    working_dir = Path(config["hirag"]["working_dir"]).expanduser().resolve()
    ensure_clean_dir(working_dir, args.force_reindex)

    openai_cfg = config.get("openai", {})
    min_embed_interval = (
        args.min_embed_interval
        if args.min_embed_interval is not None
        else float(openai_cfg.get("min_embed_interval", 0.0))
    )
    min_chat_interval = (
        args.min_chat_interval
        if args.min_chat_interval is not None
        else float(openai_cfg.get("min_chat_interval", 0.0))
    )
    max_retries = (
        args.max_retries
        if args.max_retries is not None
        else int(openai_cfg.get("max_retries", 5))
    )
    retry_backoff = (
        args.retry_backoff
        if args.retry_backoff is not None
        else float(openai_cfg.get("retry_backoff", 2.0))
    )

    embedding_func, chat_func = build_openai_functions(
        config,
        min_embed_interval=min_embed_interval,
        min_chat_interval=min_chat_interval,
        max_retries=max_retries,
        retry_backoff=retry_backoff,
    )

    graph = HiRAG(
        working_dir=str(working_dir),
        enable_llm_cache=config["hirag"]["enable_llm_cache"],
        enable_hierachical_mode=config["hirag"]["enable_hierachical_mode"],
        embedding_batch_num=config["hirag"]["embedding_batch_num"],
        embedding_func_max_async=config["hirag"]["embedding_func_max_async"],
        enable_naive_rag=config["hirag"]["enable_naive_rag"],
        embedding_func=embedding_func,
        best_model_func=chat_func,
        cheap_model_func=chat_func,
    )

    tqdm.write(f"文書数: {len(documents)} - HiRAGへ投入を開始します...")
    graph.insert(documents)
    summary = build_summary(
        graph,
        doc_ids,
        working_dir,
        batch_start=args.start,
        processed_count=processed_count,
    )
    tqdm.write(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

