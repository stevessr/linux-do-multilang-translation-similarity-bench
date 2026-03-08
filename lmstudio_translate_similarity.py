#!/usr/bin/env python3
import argparse
import csv
import json
import math
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any


DEFAULT_BASE_URL = "http://localhost:1234/v1"
DEFAULT_LANGUAGES = ["fr", "en", "ru"]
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


def post_json(url: str, payload: dict[str, Any], timeout: int) -> dict[str, Any]:
    request = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            return json.loads(response.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        body = exc.read().decode("utf-8", errors="replace")
        raise RuntimeError(f"HTTP {exc.code} {exc.reason}: {body}") from exc
    except urllib.error.URLError as exc:
        raise RuntimeError(f"无法连接到 LM Studio: {exc}") from exc


def translate_text(
    text: str,
    target_language: str,
    base_url: str,
    model: str,
    timeout: int,
    temperature: float,
) -> str:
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
                ),
            },
            {
                "role": "user",
                "content": (
                    f"Target language: {language_name} ({target_language})\n"
                    "Return translation only.\n"
                    f"Text:\n{text}"
                ),
            },
        ],
    }
    data = post_json(f"{base_url}/chat/completions", payload, timeout)
    try:
        return data["choices"][0]["message"]["content"].strip()
    except (KeyError, IndexError, TypeError) as exc:
        raise RuntimeError(f"翻译响应格式异常：{json.dumps(data, ensure_ascii=False)}") from exc


def embed_text(text: str, base_url: str, model: str, timeout: int) -> list[float]:
    payload = {
        "model": model,
        "input": text,
    }
    data = post_json(f"{base_url}/embeddings", payload, timeout)
    try:
        return data["data"][0]["embedding"]
    except (KeyError, IndexError, TypeError) as exc:
        raise RuntimeError(f"嵌入响应格式异常：{json.dumps(data, ensure_ascii=False)}") from exc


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

    for line_number, source_text in enumerate(lines, start=1):
        try:
            source_embedding = embed_text(
                source_text,
                base_url=base_url,
                model=args.embedding_model,
                timeout=args.timeout,
            )
        except Exception as exc:
            print(f"第 {line_number} 行原文 embedding 失败：{exc}", file=sys.stderr)
            continue

        for target_language in languages:
            try:
                translated_text = translate_text(
                    source_text,
                    target_language=target_language,
                    base_url=base_url,
                    model=args.translation_model,
                    timeout=args.timeout,
                    temperature=args.temperature,
                )
                translated_embedding = embed_text(
                    translated_text,
                    base_url=base_url,
                    model=args.embedding_model,
                    timeout=args.timeout,
                )
                similarity = cosine_similarity(source_embedding, translated_embedding)

                record = {
                    "line_number": line_number,
                    "target_language": target_language,
                    "source_text": source_text,
                    "translated_text": translated_text,
                    "cosine_similarity": similarity,
                }
                results.append(record)
                print(
                    f"[OK] line={line_number} lang={target_language} sim={similarity:.6f} | {translated_text}"
                )
            except Exception as exc:
                print(
                    f"[FAILED] line={line_number} lang={target_language} error={exc}",
                    file=sys.stderr,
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
    print(f"成功记录数：{len(results)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
