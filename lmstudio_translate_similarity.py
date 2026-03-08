#!/usr/bin/env python3
import argparse
import csv
import json
import math
import re
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any


DEFAULT_BASE_URL = "http://localhost:1234/v1"
DEFAULT_LANGUAGES = ["fr", "en", "ru"]
DEFAULT_DETAIL_OUTPUT = "detail.csv"
LANGUAGE_NAMES = {
    "fr": "French",
    "en": "English",
    "ru": "Russian",
    "de": "German",
    "es": "Spanish",
    "ja": "Japanese",
    "ko": "Korean",
    "it": "Italian",
    "pt": "Portuguese",
    "ar": "Arabic",
    "zh": "Chinese",
}
DETAIL_FIELDNAMES = [
    "recorded_at",
    "line_number",
    "target_language",
    "status",
    "source_text",
    "translated_text",
    "cosine_similarity",
    "translation_model",
    "embedding_model",
    "source_text_length",
    "translated_text_length",
    "source_embedding_elapsed_seconds",
    "source_embedding_prompt_tokens",
    "source_embedding_total_tokens",
    "source_embedding_prompt_eval_count",
    "source_embedding_eval_count",
    "source_embedding_tokens_per_second_raw",
    "source_embedding_prompt_tokens_per_second_raw",
    "source_embedding_eval_tokens_per_second_raw",
    "source_embedding_total_tokens_per_second_raw",
    "source_embedding_tokens_per_second",
    "translation_elapsed_seconds",
    "translation_prompt_tokens",
    "translation_completion_tokens",
    "translation_total_tokens",
    "translation_prompt_eval_count",
    "translation_eval_count",
    "translation_tokens_per_second_raw",
    "translation_prompt_tokens_per_second_raw",
    "translation_eval_tokens_per_second_raw",
    "translation_total_tokens_per_second_raw",
    "translation_characters_per_second",
    "translation_prompt_tokens_per_second",
    "translation_completion_tokens_per_second",
    "translation_total_tokens_per_second",
    "translated_embedding_elapsed_seconds",
    "translated_embedding_prompt_tokens",
    "translated_embedding_total_tokens",
    "translated_embedding_prompt_eval_count",
    "translated_embedding_eval_count",
    "translated_embedding_tokens_per_second_raw",
    "translated_embedding_prompt_tokens_per_second_raw",
    "translated_embedding_eval_tokens_per_second_raw",
    "translated_embedding_total_tokens_per_second_raw",
    "translated_embedding_tokens_per_second",
    "pair_elapsed_seconds",
    "error",
]


def post_json(url: str, payload: dict[str, Any], timeout: int) -> tuple[dict[str, Any], float]:
    request = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    started_at = time.perf_counter()
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            data = json.loads(response.read().decode("utf-8"))
            return data, time.perf_counter() - started_at
    except urllib.error.HTTPError as exc:
        body = exc.read().decode("utf-8", errors="replace")
        raise RuntimeError(f"HTTP {exc.code} {exc.reason}: {body}") from exc
    except urllib.error.URLError as exc:
        raise RuntimeError(f"无法连接到 LM Studio: {exc}") from exc


def normalize_float(value: Any) -> float | None:
    if isinstance(value, bool):
        return None
    if isinstance(value, (int, float)):
        return float(value)
    if isinstance(value, str):
        match = re.search(r"[-+]?\d*\.?\d+(?:[eE][-+]?\d+)?", value.strip())
        if match:
            return float(match.group(0))
    return None


def normalize_int(value: Any) -> int | None:
    number = normalize_float(value)
    if number is None:
        return None
    return int(number)


def normalize_duration_seconds(value: Any) -> float | None:
    number = normalize_float(value)
    if number is None:
        return None
    if float(number).is_integer():
        if number >= 100_000_000:
            return number / 1_000_000_000
        if number >= 100_000:
            return number / 1_000_000
        if number >= 1_000:
            return number / 1_000
    return number


def normalize_key(key: str) -> str:
    return re.sub(r"[^a-z0-9]+", "", key.lower())


def iter_nested_nodes(node: Any):
    if isinstance(node, dict):
        yield node
        for value in node.values():
            yield from iter_nested_nodes(value)
    elif isinstance(node, list):
        for item in node:
            yield from iter_nested_nodes(item)


def find_first_numeric_value(
    data: dict[str, Any],
    candidate_keys: list[str],
    *,
    duration: bool = False,
) -> float | None:
    normalized_candidates = {normalize_key(key) for key in candidate_keys}
    for node in iter_nested_nodes(data):
        if not isinstance(node, dict):
            continue
        for key, value in node.items():
            if normalize_key(str(key)) in normalized_candidates:
                if duration:
                    return normalize_duration_seconds(value)
                return normalize_float(value)
    return None


def first_non_none(*values: Any) -> Any:
    for value in values:
        if value is not None:
            return value
    return None


def sum_known_ints(*values: int | None) -> int | None:
    known_values = [value for value in values if value is not None]
    if not known_values:
        return None
    return sum(known_values)


def safe_divide(numerator: int | float | None, denominator: int | float | None) -> float | None:
    if numerator is None or denominator is None or denominator <= 0:
        return None
    return float(numerator) / float(denominator)


def extract_usage(data: dict[str, Any]) -> dict[str, int | None]:
    usage = data.get("usage")
    if not isinstance(usage, dict):
        return {
            "prompt_tokens": None,
            "completion_tokens": None,
            "total_tokens": None,
        }

    return {
        "prompt_tokens": normalize_int(usage.get("prompt_tokens")),
        "completion_tokens": normalize_int(usage.get("completion_tokens")),
        "total_tokens": normalize_int(usage.get("total_tokens")),
    }


def extract_lmstudio_stats(data: dict[str, Any]) -> dict[str, int | float | None]:
    prompt_eval_count = normalize_int(find_first_numeric_value(data, ["prompt_eval_count"]))
    eval_count = normalize_int(find_first_numeric_value(data, ["eval_count"]))
    prompt_eval_duration_seconds = find_first_numeric_value(
        data,
        ["prompt_eval_duration"],
        duration=True,
    )
    eval_duration_seconds = find_first_numeric_value(
        data,
        ["eval_duration"],
        duration=True,
    )
    total_duration_seconds = find_first_numeric_value(
        data,
        ["total_duration"],
        duration=True,
    )
    tokens_per_second_raw = find_first_numeric_value(
        data,
        ["tokens_per_second", "tokens/s", "token_per_second"],
    )
    prompt_tokens_per_second_raw = find_first_numeric_value(
        data,
        [
            "prompt_tokens_per_second",
            "prompt_tokens_per_sec",
            "prompt_eval_tokens_per_second",
            "prompt_eval_rate",
        ],
    )
    eval_tokens_per_second_raw = find_first_numeric_value(
        data,
        [
            "eval_tokens_per_second",
            "completion_tokens_per_second",
            "completion_tokens_per_sec",
            "generated_tokens_per_second",
        ],
    )
    total_tokens_per_second_raw = find_first_numeric_value(
        data,
        ["total_tokens_per_second", "overall_tokens_per_second"],
    )
    total_eval_tokens = sum_known_ints(prompt_eval_count, eval_count)

    prompt_tokens_per_second = first_non_none(
        prompt_tokens_per_second_raw,
        tokens_per_second_raw if eval_count is None else None,
        safe_divide(prompt_eval_count, prompt_eval_duration_seconds),
    )
    eval_tokens_per_second = first_non_none(
        eval_tokens_per_second_raw,
        tokens_per_second_raw,
        safe_divide(eval_count, eval_duration_seconds),
    )
    total_tokens_per_second = first_non_none(
        total_tokens_per_second_raw,
        tokens_per_second_raw,
        safe_divide(total_eval_tokens, total_duration_seconds),
    )

    return {
        "prompt_eval_count": prompt_eval_count,
        "eval_count": eval_count,
        "tokens_per_second_raw": tokens_per_second_raw,
        "prompt_tokens_per_second_raw": prompt_tokens_per_second_raw,
        "eval_tokens_per_second_raw": eval_tokens_per_second_raw,
        "total_tokens_per_second_raw": total_tokens_per_second_raw,
        "prompt_tokens_per_second": prompt_tokens_per_second,
        "eval_tokens_per_second": eval_tokens_per_second,
        "total_tokens_per_second": total_tokens_per_second,
    }


def current_timestamp() -> str:
    return time.strftime("%Y-%m-%d %H:%M:%S", time.localtime())


def csv_value(value: Any) -> Any:
    if value is None:
        return ""
    if isinstance(value, float):
        return f"{value:.6f}"
    return value


def format_metric(value: Any, precision: int = 2, width: int = 0) -> str:
    if value is None:
        text = "-"
    elif isinstance(value, bool):
        text = "-"
    elif isinstance(value, int):
        text = str(value)
    elif isinstance(value, float):
        text = f"{value:.{precision}f}"
    else:
        text = str(value)
    if width > 0:
        return f"{text:>{width}}"
    return text


def truncate_text(text: str, limit: int = 80) -> str:
    safe_text = text.replace("\n", "\\n")
    if len(safe_text) <= limit:
        return safe_text
    return safe_text[: limit - 1] + "…"


def print_success_line(
    line_number: int,
    target_language: str,
    similarity: float | None,
    translation_total_tokens: int | None,
    translation_total_tokens_per_second: float | None,
    pair_elapsed_seconds: float,
    translated_text: str,
) -> None:
    print(
        " | ".join(
            [
                "OK  ",
                f"line={line_number:03d}",
                f"lang={target_language:<5}",
                f"sim={format_metric(similarity, 6, 10)}",
                f"tokens={format_metric(translation_total_tokens, 0, 6)}",
                f"tok/s={format_metric(translation_total_tokens_per_second, 2, 8)}",
                f"elapsed={format_metric(pair_elapsed_seconds, 3, 7)}s",
            ]
        )
        + f" | text={truncate_text(translated_text)}"
    )


def print_failure_line(
    line_number: int,
    target_language: str,
    stage: str,
    error_message: str,
    translation_total_tokens: int | None,
    translation_total_tokens_per_second: float | None,
    pair_elapsed_seconds: float,
) -> None:
    print(
        " | ".join(
            [
                "FAIL",
                f"line={line_number:03d}",
                f"lang={target_language:<5}",
                f"stage={stage:<19}",
                f"tokens={format_metric(translation_total_tokens, 0, 6)}",
                f"tok/s={format_metric(translation_total_tokens_per_second, 2, 8)}",
                f"elapsed={format_metric(pair_elapsed_seconds, 3, 7)}s",
            ]
        )
        + f" | error={truncate_text(error_message, 140)}"
    )


def write_detail_record(detail_writer: csv.DictWriter, detail_file: Any, record: dict[str, Any]) -> None:
    row = {field: csv_value(record.get(field)) for field in DETAIL_FIELDNAMES}
    detail_writer.writerow(row)
    detail_file.flush()


def translate_text(
    text: str,
    target_language: str,
    base_url: str,
    model: str,
    timeout: int,
    temperature: float,
) -> dict[str, Any]:
    language_name = LANGUAGE_NAMES.get(target_language, target_language)
    payload = {
        "model": model,
        "temperature": temperature,
        "messages": [
            {
                "role": "system",
                "content": (
                    "You are a translation engine. Translate the user text into the target language only. "
                    "Do not explain. Do not add notes. Preserve product names, technical terms, codes, and URLs when appropriate."
                    "enable_thinking=false"
                ),
            },
            {
                "role": "user",
                "content": (
                    f"</think>\n"
                    f"Target language: {language_name} ({target_language})\n"
                    "Return translation only.\n"
                    f"Text:\n{text}"
                ),
            },
        ],
    }
    data, elapsed_seconds = post_json(f"{base_url}/chat/completions", payload, timeout)
    try:
        translated_text = data["choices"][0]["message"]["content"].strip()
    except (KeyError, IndexError, TypeError) as exc:
        raise RuntimeError(f"翻译响应格式异常：{json.dumps(data, ensure_ascii=False)}") from exc

    return {
        "text": translated_text,
        "elapsed_seconds": elapsed_seconds,
        "usage": extract_usage(data),
        "stats": extract_lmstudio_stats(data),
    }


def embed_text(text: str, base_url: str, model: str, timeout: int) -> dict[str, Any]:
    payload = {
        "model": model,
        "input": text,
    }
    data, elapsed_seconds = post_json(f"{base_url}/embeddings", payload, timeout)
    try:
        embedding = data["data"][0]["embedding"]
    except (KeyError, IndexError, TypeError) as exc:
        raise RuntimeError(f"嵌入响应格式异常：{json.dumps(data, ensure_ascii=False)}") from exc

    return {
        "embedding": embedding,
        "elapsed_seconds": elapsed_seconds,
        "usage": extract_usage(data),
        "stats": extract_lmstudio_stats(data),
    }


def cosine_similarity(vector_a: list[float], vector_b: list[float]) -> float:
    if len(vector_a) != len(vector_b):
        raise ValueError(f"向量维度不一致：{len(vector_a)} != {len(vector_b)}")

    dot_product = sum(a * b for a, b in zip(vector_a, vector_b))
    norm_a = math.sqrt(sum(a * a for a in vector_a))
    norm_b = math.sqrt(sum(b * b for b in vector_b))

    if norm_a == 0 or norm_b == 0:
        raise ValueError("检测到零向量，无法计算余弦相似度")

    return dot_product / (norm_a * norm_b)


def normalize_lines(text: str) -> list[str]:
    return [line.strip() for line in text.splitlines() if line.strip()]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="按行调用 LM Studio 翻译 input.txt，并比较原文与译文的 embedding 相似度"
    )
    parser.add_argument(
        "--input",
        default="input.txt",
        help="输入文本文件路径，默认 input.txt",
    )
    parser.add_argument(
        "--output",
        default="translation_similarity.csv",
        help="输出 CSV 路径，默认 translation_similarity.csv",
    )
    parser.add_argument(
        "--json-output",
        default="translation_similarity.jsonl",
        help="输出 JSONL 路径，默认 translation_similarity.jsonl",
    )
    parser.add_argument(
        "--detail-output",
        default=DEFAULT_DETAIL_OUTPUT,
        help="实时细节 CSV 路径，默认 detail.csv",
    )
    parser.add_argument(
        "--base-url",
        default=DEFAULT_BASE_URL,
        help="LM Studio OpenAI 兼容 API 基础地址，默认 http://localhost:1234/v1",
    )
    parser.add_argument(
        "--translation-model",
        required=True,
        help="用于翻译的模型名称，例如 qwen/qwen3-8b",
    )
    parser.add_argument(
        "--embedding-model",
        required=True,
        help="用于 embedding 的模型名称，例如 text-embedding-nomic-embed-text-v1.5",
    )
    parser.add_argument(
        "--languages",
        default=",".join(DEFAULT_LANGUAGES),
        help="目标语言列表，逗号分隔，例如 fr,en,ru,de",
    )
    parser.add_argument(
        "--temperature",
        type=float,
        default=0.0,
        help="翻译温度，默认 0.0",
    )
    parser.add_argument(
        "--timeout",
        type=int,
        default=120,
        help="单次请求超时秒数，默认 120",
    )
    parser.add_argument(
        "--sleep",
        type=float,
        default=0.0,
        help="每次翻译后暂停秒数，默认 0",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    input_path = Path(args.input)
    output_path = Path(args.output)
    json_output_path = Path(args.json_output)
    detail_output_path = Path(args.detail_output)

    if not input_path.exists():
        print(f"输入文件不存在：{input_path}", file=sys.stderr)
        return 1

    languages = [lang.strip() for lang in args.languages.split(",") if lang.strip()]
    if not languages:
        print("至少需要一个目标语言，例如 --languages fr,en,ru", file=sys.stderr)
        return 1

    lines = normalize_lines(input_path.read_text(encoding="utf-8"))
    if not lines:
        print("输入文件为空或没有可处理的非空行", file=sys.stderr)
        return 1

    base_url = args.base_url.rstrip("/")
    results: list[dict[str, Any]] = []

    print(f"读取到 {len(lines)} 行文本，目标语言：{', '.join(languages)}")
    print("提示：跨语言相似度请优先使用多语言 embedding 模型，否则结果参考意义有限。")
    print(f"细节将实时写入：{detail_output_path}")

    with detail_output_path.open("w", encoding="utf-8", newline="") as detail_file:
        detail_writer = csv.DictWriter(detail_file, fieldnames=DETAIL_FIELDNAMES)
        detail_writer.writeheader()
        detail_file.flush()

        for line_number, source_text in enumerate(lines, start=1):
            try:
                source_embedding_info = embed_text(
                    source_text,
                    base_url=base_url,
                    model=args.embedding_model,
                    timeout=args.timeout,
                )
            except Exception as exc:
                error_message = str(exc)
                print_failure_line(
                    line_number=line_number,
                    target_language="*",
                    stage="source_embedding",
                    error_message=error_message,
                    translation_total_tokens=None,
                    translation_total_tokens_per_second=None,
                    pair_elapsed_seconds=0.0,
                )
                for target_language in languages:
                    write_detail_record(
                        detail_writer,
                        detail_file,
                        {
                            "recorded_at": current_timestamp(),
                            "line_number": line_number,
                            "target_language": target_language,
                            "status": "source_embedding_failed",
                            "source_text": source_text,
                            "translation_model": args.translation_model,
                            "embedding_model": args.embedding_model,
                            "source_text_length": len(source_text),
                            "error": error_message,
                        },
                    )
                continue

            source_usage = source_embedding_info["usage"]
            source_stats = source_embedding_info["stats"]
            source_prompt_tokens = first_non_none(
                source_usage.get("prompt_tokens"),
                source_stats.get("prompt_eval_count"),
            )
            source_total_tokens = first_non_none(
                source_usage.get("total_tokens"),
                source_prompt_tokens,
                sum_known_ints(
                    source_stats.get("prompt_eval_count"),
                    source_stats.get("eval_count"),
                ),
            )
            source_embedding_tokens_per_second = first_non_none(
                source_stats.get("total_tokens_per_second"),
                source_stats.get("prompt_tokens_per_second"),
                source_stats.get("eval_tokens_per_second"),
                safe_divide(source_total_tokens, source_embedding_info["elapsed_seconds"]),
            )

            for target_language in languages:
                pair_started_at = time.perf_counter()
                translated_text = ""
                similarity: float | None = None
                translation_info: dict[str, Any] | None = None
                translated_embedding_info: dict[str, Any] | None = None
                status = "success"
                error_message = ""
                stage = "translation"

                try:
                    translation_info = translate_text(
                        source_text,
                        target_language=target_language,
                        base_url=base_url,
                        model=args.translation_model,
                        timeout=args.timeout,
                        temperature=args.temperature,
                    )
                    translated_text = translation_info["text"]

                    stage = "translated_embedding"
                    translated_embedding_info = embed_text(
                        translated_text,
                        base_url=base_url,
                        model=args.embedding_model,
                        timeout=args.timeout,
                    )

                    stage = "similarity"
                    similarity = cosine_similarity(
                        source_embedding_info["embedding"],
                        translated_embedding_info["embedding"],
                    )

                    record = {
                        "line_number": line_number,
                        "target_language": target_language,
                        "source_text": source_text,
                        "translated_text": translated_text,
                        "cosine_similarity": similarity,
                    }
                    results.append(record)
                except Exception as exc:
                    status = f"{stage}_failed"
                    error_message = str(exc)

                translation_usage = translation_info["usage"] if translation_info else {}
                translation_stats = translation_info["stats"] if translation_info else {}
                translated_embedding_usage = translated_embedding_info["usage"] if translated_embedding_info else {}
                translated_embedding_stats = translated_embedding_info["stats"] if translated_embedding_info else {}
                translation_elapsed_seconds = (
                    translation_info["elapsed_seconds"] if translation_info else None
                )
                translated_embedding_elapsed_seconds = (
                    translated_embedding_info["elapsed_seconds"] if translated_embedding_info else None
                )
                pair_elapsed_seconds = time.perf_counter() - pair_started_at

                translation_prompt_tokens = first_non_none(
                    translation_usage.get("prompt_tokens"),
                    translation_stats.get("prompt_eval_count"),
                )
                translation_completion_tokens = first_non_none(
                    translation_usage.get("completion_tokens"),
                    translation_stats.get("eval_count"),
                )
                translation_total_tokens = first_non_none(
                    translation_usage.get("total_tokens"),
                    sum_known_ints(translation_prompt_tokens, translation_completion_tokens),
                )
                translation_prompt_tokens_per_second = first_non_none(
                    translation_stats.get("prompt_tokens_per_second"),
                    safe_divide(translation_prompt_tokens, translation_elapsed_seconds),
                )
                translation_completion_tokens_per_second = first_non_none(
                    translation_stats.get("eval_tokens_per_second"),
                    safe_divide(translation_completion_tokens, translation_elapsed_seconds),
                )
                translation_total_tokens_per_second = first_non_none(
                    translation_stats.get("total_tokens_per_second"),
                    safe_divide(translation_total_tokens, translation_elapsed_seconds),
                )

                translated_embedding_prompt_tokens = first_non_none(
                    translated_embedding_usage.get("prompt_tokens"),
                    translated_embedding_stats.get("prompt_eval_count"),
                )
                translated_embedding_total_tokens = first_non_none(
                    translated_embedding_usage.get("total_tokens"),
                    translated_embedding_prompt_tokens,
                    sum_known_ints(
                        translated_embedding_stats.get("prompt_eval_count"),
                        translated_embedding_stats.get("eval_count"),
                    ),
                )
                translated_embedding_tokens_per_second = first_non_none(
                    translated_embedding_stats.get("total_tokens_per_second"),
                    translated_embedding_stats.get("prompt_tokens_per_second"),
                    translated_embedding_stats.get("eval_tokens_per_second"),
                    safe_divide(
                        translated_embedding_total_tokens,
                        translated_embedding_elapsed_seconds,
                    ),
                )

                detail_record = {
                    "recorded_at": current_timestamp(),
                    "line_number": line_number,
                    "target_language": target_language,
                    "status": status,
                    "source_text": source_text,
                    "translated_text": translated_text,
                    "cosine_similarity": similarity,
                    "translation_model": args.translation_model,
                    "embedding_model": args.embedding_model,
                    "source_text_length": len(source_text),
                    "translated_text_length": len(translated_text) if translated_text else None,
                    "source_embedding_elapsed_seconds": source_embedding_info["elapsed_seconds"],
                    "source_embedding_prompt_tokens": source_prompt_tokens,
                    "source_embedding_total_tokens": source_total_tokens,
                    "source_embedding_prompt_eval_count": source_stats.get("prompt_eval_count"),
                    "source_embedding_eval_count": source_stats.get("eval_count"),
                    "source_embedding_tokens_per_second_raw": source_stats.get("tokens_per_second_raw"),
                    "source_embedding_prompt_tokens_per_second_raw": source_stats.get("prompt_tokens_per_second_raw"),
                    "source_embedding_eval_tokens_per_second_raw": source_stats.get("eval_tokens_per_second_raw"),
                    "source_embedding_total_tokens_per_second_raw": source_stats.get("total_tokens_per_second_raw"),
                    "source_embedding_tokens_per_second": source_embedding_tokens_per_second,
                    "translation_elapsed_seconds": translation_elapsed_seconds,
                    "translation_prompt_tokens": translation_prompt_tokens,
                    "translation_completion_tokens": translation_completion_tokens,
                    "translation_total_tokens": translation_total_tokens,
                    "translation_prompt_eval_count": translation_stats.get("prompt_eval_count"),
                    "translation_eval_count": translation_stats.get("eval_count"),
                    "translation_tokens_per_second_raw": translation_stats.get("tokens_per_second_raw"),
                    "translation_prompt_tokens_per_second_raw": translation_stats.get("prompt_tokens_per_second_raw"),
                    "translation_eval_tokens_per_second_raw": translation_stats.get("eval_tokens_per_second_raw"),
                    "translation_total_tokens_per_second_raw": translation_stats.get("total_tokens_per_second_raw"),
                    "translation_characters_per_second": safe_divide(
                        len(translated_text) if translated_text else None,
                        translation_elapsed_seconds,
                    ),
                    "translation_prompt_tokens_per_second": translation_prompt_tokens_per_second,
                    "translation_completion_tokens_per_second": translation_completion_tokens_per_second,
                    "translation_total_tokens_per_second": translation_total_tokens_per_second,
                    "translated_embedding_elapsed_seconds": translated_embedding_elapsed_seconds,
                    "translated_embedding_prompt_tokens": translated_embedding_prompt_tokens,
                    "translated_embedding_total_tokens": translated_embedding_total_tokens,
                    "translated_embedding_prompt_eval_count": translated_embedding_stats.get("prompt_eval_count"),
                    "translated_embedding_eval_count": translated_embedding_stats.get("eval_count"),
                    "translated_embedding_tokens_per_second_raw": translated_embedding_stats.get("tokens_per_second_raw"),
                    "translated_embedding_prompt_tokens_per_second_raw": translated_embedding_stats.get("prompt_tokens_per_second_raw"),
                    "translated_embedding_eval_tokens_per_second_raw": translated_embedding_stats.get("eval_tokens_per_second_raw"),
                    "translated_embedding_total_tokens_per_second_raw": translated_embedding_stats.get("total_tokens_per_second_raw"),
                    "translated_embedding_tokens_per_second": translated_embedding_tokens_per_second,
                    "pair_elapsed_seconds": pair_elapsed_seconds,
                    "error": error_message,
                }
                write_detail_record(detail_writer, detail_file, detail_record)

                if status == "success":
                    print_success_line(
                        line_number=line_number,
                        target_language=target_language,
                        similarity=similarity,
                        translation_total_tokens=translation_total_tokens,
                        translation_total_tokens_per_second=translation_total_tokens_per_second,
                        pair_elapsed_seconds=pair_elapsed_seconds,
                        translated_text=translated_text,
                    )
                else:
                    print_failure_line(
                        line_number=line_number,
                        target_language=target_language,
                        stage=stage,
                        error_message=error_message,
                        translation_total_tokens=translation_total_tokens,
                        translation_total_tokens_per_second=translation_total_tokens_per_second,
                        pair_elapsed_seconds=pair_elapsed_seconds,
                    )

                if args.sleep > 0:
                    time.sleep(args.sleep)

    if not results:
        print("没有成功生成任何结果", file=sys.stderr)
        return 1

    with output_path.open("w", encoding="utf-8", newline="") as csv_file:
        writer = csv.DictWriter(
            csv_file,
            fieldnames=[
                "line_number",
                "target_language",
                "source_text",
                "translated_text",
                "cosine_similarity",
            ],
        )
        writer.writeheader()
        writer.writerows(results)

    with json_output_path.open("w", encoding="utf-8") as jsonl_file:
        for item in results:
            jsonl_file.write(json.dumps(item, ensure_ascii=False) + "\n")

    print(f"\n已写出 CSV: {output_path}")
    print(f"已写出 JSONL: {json_output_path}")
    print(f"已实时写出 detail CSV: {detail_output_path}")
    print(f"成功记录数：{len(results)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
