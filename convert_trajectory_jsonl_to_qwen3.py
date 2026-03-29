#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from pathlib import Path

import unsloth
from transformers import AutoTokenizer
from unsloth.chat_templates import get_chat_template


DEFAULT_MODEL_NAME = "unsloth/Qwen3-4B-Instruct-2507"
DEFAULT_CHAT_TEMPLATE = "qwen3-instruct"
DEFAULT_MAX_TOKENS = 32_768


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Convert trajectory JSONL into Qwen3/Unsloth training JSONL with "
            "normalized conversations and optional length filtering."
        )
    )
    parser.add_argument(
        "--input",
        required=True,
        help="Path to source JSONL with trajectory rows.",
    )
    parser.add_argument(
        "--output",
        required=True,
        help="Path to output JSONL in training-ready format.",
    )
    parser.add_argument(
        "--model-name",
        default=DEFAULT_MODEL_NAME,
        help=f"Tokenizer model name. Default: {DEFAULT_MODEL_NAME}",
    )
    parser.add_argument(
        "--chat-template",
        default=DEFAULT_CHAT_TEMPLATE,
        help=f"Chat template name. Default: {DEFAULT_CHAT_TEMPLATE}",
    )
    parser.add_argument(
        "--max-tokens",
        type=int,
        default=DEFAULT_MAX_TOKENS,
        help=f"Drop trajectories whose rendered length exceeds this. Default: {DEFAULT_MAX_TOKENS}",
    )
    parser.add_argument(
        "--max-source-rows",
        type=int,
        default=None,
        help="Optional cap on the number of source rows to process.",
    )
    return parser.parse_args()


def extract_content(message: dict) -> str:
    role = message.get("role")
    if role == "system":
        return str(
            message.get("system_prompt")
            or message.get("text")
            or message.get("content")
            or ""
        )
    return str(message.get("text") or message.get("content") or "")


def normalize_tool_calls(raw_tool_calls: list | None) -> list:
    normalized = []
    for tool_call in raw_tool_calls or []:
        fn = tool_call.get("function") or {}
        name = fn.get("name")
        arguments = fn.get("arguments", {})
        if not name:
            continue
        if isinstance(arguments, str):
            stripped = arguments.strip()
            if stripped:
                try:
                    arguments = json.loads(stripped)
                except json.JSONDecodeError:
                    arguments = stripped
            else:
                arguments = {}
        normalized.append(
            {
                "function": {
                    "name": name,
                    "arguments": arguments,
                }
            }
        )
    return normalized


def normalize_message(message: dict) -> dict | None:
    role = message.get("role")
    if role == "ai":
        role = "assistant"

    if role not in {"system", "user", "assistant", "tool"}:
        return None

    normalized = {
        "role": role,
        "content": extract_content(message),
    }

    if role == "assistant":
        tool_calls = normalize_tool_calls(message.get("tool_calls"))
        if tool_calls:
            normalized["tool_calls"] = tool_calls

    return normalized


def normalize_conversation(row: dict) -> list:
    conversations = []
    for message in row.get("conversation", []):
        normalized = normalize_message(message)
        if normalized is not None:
            conversations.append(normalized)
    return conversations


def build_tokenizer(model_name: str, chat_template: str):
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    tokenizer = get_chat_template(tokenizer, chat_template=chat_template)
    return tokenizer


def rendered_token_count(tokenizer, conversations: list) -> int:
    encoded = tokenizer.apply_chat_template(
        conversations,
        tokenize=True,
        add_generation_prompt=False,
    )
    return len(encoded["input_ids"])


def convert_row(row: dict, tokenizer, max_tokens: int) -> dict | None:
    conversations = normalize_conversation(row)
    if not conversations:
        return None

    token_count = rendered_token_count(tokenizer, conversations)
    if token_count > max_tokens:
        return None

    return {
        "instance_id": row.get("instance_id"),
        "trajectory_id": row.get("trajectory_id"),
        "conversations": conversations,
        "rendered_token_count": token_count,
    }


def main() -> None:
    args = parse_args()

    input_path = Path(args.input)
    output_path = Path(args.output)
    temp_path = output_path.with_suffix(output_path.suffix + ".tmp")

    if not input_path.exists():
        raise FileNotFoundError(f"Input file not found: {input_path}")

    tokenizer = build_tokenizer(args.model_name, args.chat_template)

    total_rows = 0
    written_rows = 0
    dropped_rows = 0
    kept_token_counts = []

    with input_path.open("r", encoding="utf-8") as src, temp_path.open("w", encoding="utf-8") as dst:
        for row_index, line in enumerate(src):
            if args.max_source_rows is not None and row_index >= args.max_source_rows:
                break

            total_rows += 1
            converted = convert_row(json.loads(line), tokenizer, args.max_tokens)
            if converted is None:
                dropped_rows += 1
                continue

            kept_token_counts.append(int(converted["rendered_token_count"]))
            dst.write(json.dumps(converted, ensure_ascii=False) + "\n")
            written_rows += 1

    temp_path.replace(output_path)

    summary = {
        "input_path": str(input_path),
        "output_path": str(output_path),
        "total_rows": total_rows,
        "written_rows": written_rows,
        "dropped_rows": dropped_rows,
        "max_source_rows": args.max_source_rows,
        "max_tokens": args.max_tokens,
        "min_tokens_kept": min(kept_token_counts) if kept_token_counts else 0,
        "median_tokens_kept": (
            sorted(kept_token_counts)[len(kept_token_counts) // 2]
            if kept_token_counts
            else 0
        ),
        "max_tokens_kept": max(kept_token_counts) if kept_token_counts else 0,
    }
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
