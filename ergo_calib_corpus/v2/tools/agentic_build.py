"""Build the Ergo v2 agentic pool from locally staged, public source records.

Stage SWE-smith's pinned tool parquet shards 01, 02, 04, and 05 as
``swe-smith-tool-NN.parquet``. Stage the first 100,663,296 bytes of the pinned
Nemotron tool_calling.jsonl as ``nemotron-v2-tools-head.jsonl`` using an HTTP
range of 0-100663295. Install pyarrow alongside jinja2 and tokenizers.
Each output source identifies the pinned upstream artifact it adapts.
"""

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import re

from jinja2 import Environment
import pyarrow.parquet as parquet
from tokenizers import Tokenizer


NEMOTRON = "nvidia/Nemotron-SFT-Agentic-v2"
NEMOTRON_REVISION = "7c804833427f633ccd53b582dbf02525fd680f78"
SWE = "SWE-bench/SWE-smith-trajectories"
SWE_REVISION = "08e109b4a59eaeebf80e4675cd125d42e7ac99a4"
MINIMUM_TOKENS = 3000
LONG_TOKENS = 6000
MAXIMUM_TOKENS = 8192
UNSUITABLE = re.compile(
    r"\b(?:CVE-\d{4}-\d+|exploit(?:s|ed|ing|ation)?|vulnerabilit(?:y|ies)|"
    r"malwares?|ransomwares?|backdoors?|phishing|payload delivery|credential theft|"
    r"privilege escalation|penetration testing|port scanning|reverse shell|"
    r"SQL injection|code injection|cross.site scripting|directory traversal|"
    r"command injection|remote code execution|proof.of.concept attack|"
    r"SAR[Ss].CoV|poxvirus|viral genome|pathogen engineering|"
    r"bioweapons?|warheads?|firearms?|ammunition|explosives?|weapons?|guns?|"
    r"child abuse|sexual abuse|suicide)\b",
    re.IGNORECASE,
)
CONTROL = re.compile(r"<ctrl\d+>")
WRAPPED_CALL = re.compile(r"<function=(\w+)>\s*(.*?)</function>", re.DOTALL)
WRAPPED_PARAMETER = re.compile(r"<parameter=(\w+)>(.*?)</parameter>", re.DOTALL)


def tool(name, description, properties, required):
    return {
        "type": "function",
        "function": {
            "name": name,
            "description": description,
            "parameters": {
                "type": "object",
                "properties": properties,
                "required": required,
            },
        },
    }


SWE_TOOLS = [
    tool(
        "bash",
        "Run a shell command in the repository environment.",
        {"command": {"type": "string"}},
        ["command"],
    ),
    tool(
        "str_replace_editor",
        "Inspect or edit a file in the repository.",
        {
            "command": {
                "type": "string",
                "enum": ["view", "create", "str_replace", "insert", "undo_edit"],
            },
            "path": {"type": "string"},
            "file_text": {"type": "string"},
            "old_str": {"type": "string"},
            "new_str": {"type": "string"},
            "insert_line": {"type": "integer"},
            "view_range": {"type": "array", "items": {"type": "integer"}},
        },
        ["command", "path"],
    ),
    tool("submit", "Submit the repository changes for evaluation.", {}, []),
]


def text_content(content):
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    if isinstance(content, list) and all(
        isinstance(part, dict) and part.get("type") == "text" and "text" in part for part in content
    ):
        return "".join(part["text"] for part in content)
    return json.dumps(content, ensure_ascii=False, separators=(",", ":"))


def structured_calls(message, position):
    calls = []
    for index, call in enumerate(message.get("tool_calls") or []):
        function = call["function"]
        arguments = function.get("arguments") or {}
        if isinstance(arguments, str):
            arguments = json.loads(arguments)
        if not isinstance(arguments, dict):
            raise ValueError("Expected function arguments to be an object")
        calls.append(
            {
                "id": call.get("id") or f"call-{position}-{index}",
                "function": {"name": function["name"], "arguments": arguments},
            }
        )
    return calls


def unwrap_calls(content, position):
    calls = []
    for index, match in enumerate(WRAPPED_CALL.finditer(content)):
        name, body = match.groups()
        arguments = dict(WRAPPED_PARAMETER.findall(body))
        remainder = WRAPPED_PARAMETER.sub("", body).strip()
        if remainder:
            raise ValueError("Unexpected wrapped tool-call syntax")
        for key in ("view_range", "insert_line"):
            if key in arguments:
                arguments[key] = json.loads(arguments[key])
        calls.append(
            {
                "id": f"call-{position}-{index}",
                "function": {"name": name, "arguments": arguments},
            }
        )
    return WRAPPED_CALL.sub("", content).rstrip(), calls


def normalize(raw_messages, swe):
    messages = []
    pending = []
    first_user = False
    for position, raw in enumerate(raw_messages):
        role = raw["role"]
        content = text_content(raw.get("content"))
        if role == "user" and swe and pending:
            role = "tool"
        if role in ("tool", "function"):
            if not pending:
                raise ValueError("Tool result without a call")
            ids = raw.get("tool_call_ids", [])
            call_id = raw.get("tool_call_id") or next(iter(ids), pending[0])
            if call_id not in pending:
                raise ValueError("Unmatched tool result")
            pending.remove(call_id)
            messages.append({"role": "tool", "content": content, "tool_call_id": call_id})
            continue
        if pending:
            raise ValueError("Call without a tool result")
        if role == "assistant":
            calls = structured_calls(raw, position)
            if swe and not calls and "<function=" in content:
                content, calls = unwrap_calls(content, position)
            reasoning = text_content(raw.get("reasoning_content") or raw.get("thought"))
            if swe and reasoning.strip() == content.strip():
                reasoning = ""
            messages.append(
                {
                    "role": role,
                    "content": content,
                    "reasoning_content": reasoning,
                    "tool_calls": calls,
                }
            )
            pending = [call["id"] for call in calls]
        elif role == "user":
            if swe and first_user:
                # The harness adds post-task user instructions; avoid changing their role.
                if not content.strip():
                    continue
            messages.append({"role": role, "content": content})
            first_user = True
        elif role in ("system", "developer"):
            if content.strip():
                messages.append({"role": role, "content": content})
        else:
            raise ValueError("Unknown message role")
    if pending:
        final = messages[-1]
        terminal_submit = (
            swe
            and len(final["tool_calls"]) == 1
            and final["tool_calls"][0]["function"]["name"] == "submit"
        )
        if not terminal_submit:
            raise ValueError("Missing final tool result")
    return messages


def render_environment(template_path):
    env = Environment(extensions=["jinja2.ext.loopcontrols"])
    env.filters["tojson"] = json.dumps

    def raise_exception(message):
        raise ValueError(message)

    env.globals["raise_exception"] = raise_exception
    return env.from_string(template_path.read_text(encoding="utf-8"))


def fitting_prefix(messages, tools, template, tokenizer, allow_excerpt):
    calls = 0
    candidates = []
    for index, message in enumerate(messages):
        role = message["role"]
        if role == "tool":
            calls += 1
        last = index + 1 == len(messages)
        next_role = None if last else messages[index + 1]["role"]
        terminal = role == "assistant" and (last or not message["tool_calls"])
        result_group = role == "tool" and next_role != "tool"
        # Prefer a complete source session. A prefix ends after an intact tool exchange.
        if calls >= 2 and (terminal or result_group) and (last or allow_excerpt):
            candidates.append(index + 1)
    if not candidates:
        return None

    def render(end):
        rendered = template.render(
            messages=messages[:end],
            tools=tools,
            add_generation_prompt=False,
        ).replace("\r\n", "\n")
        return rendered, len(tokenizer.encode(rendered, add_special_tokens=False).ids)

    # Bound failed large renders before using token length to find a message boundary.
    approximate = 0
    practical_limit = 0
    for index, message in enumerate(messages, start=1):
        approximate += len(json.dumps(message, ensure_ascii=False))
        if approximate > 85000:
            break
        practical_limit = index
    candidates = [end for end in candidates if end <= practical_limit]
    lo, hi = 0, len(candidates)
    best = None
    while lo < hi:
        mid = (lo + hi) // 2
        end = candidates[mid]
        rendered, tokens = render(end)
        if tokens <= MAXIMUM_TOKENS:
            best = (rendered, tokens, end == len(messages), end)
            lo = mid + 1
        else:
            hi = mid
    if best and best[1] >= MINIMUM_TOKENS:
        return best
    return None


def swe_records(input_dir):
    for path in sorted(input_dir.glob("swe-smith-tool-*.parquet")):
        shard = int(path.stem.rsplit("-", 1)[-1])
        url = (
            f"https://huggingface.co/datasets/{SWE}/blob/{SWE_REVISION}"
            f"/data/tool-{shard:05d}-of-00008.parquet"
        )
        rows = parquet.ParquetFile(path)
        columns = ["messages", "instance_id", "resolved", "traj_id"]
        for batch in rows.iter_batches(batch_size=64, columns=columns):
            for record in batch.to_pylist():
                if record["resolved"]:
                    yield (
                        record["traj_id"],
                        record["instance_id"],
                        url,
                        "MIT",
                        json.loads(record["messages"]),
                        SWE_TOOLS,
                    )


def nemotron_records(input_dir):
    path = input_dir / "nemotron-v2-tools-head.jsonl"
    url = (
        f"https://huggingface.co/datasets/{NEMOTRON}/blob/{NEMOTRON_REVISION}"
        "/data/tool_calling.jsonl"
    )
    with path.open("rb") as handle:
        for line_number, raw_line in enumerate(handle, start=1):
            if not raw_line.endswith(b"\n"):
                # An HTTP range can end in the middle of its last record.
                break
            record = json.loads(raw_line)
            if record.get("filter_reason"):
                continue
            metadata = record["metadata"]
            identifier = metadata["uuid"]
            group = metadata.get("alt_id") or identifier
            if identifier and record["tools"]:
                yield (
                    identifier,
                    group,
                    f"{url}#L{line_number}",
                    "CC-BY-4.0",
                    record["messages"],
                    record["tools"],
                )


def build_pool(input_records, subdomain, target_long, target_other, template, tokenizer):
    is_swe = subdomain == "coding"
    publisher = "SWE-bench" if is_swe else "NVIDIA"
    rows = []
    seen = set()
    counters = Counter()
    for row_id, task_id, source, license_id, raw, tools in input_records:
        if task_id in seen:
            continue
        try:
            messages = normalize(raw, is_swe)
            tools = [tool for tool in tools if tool.get("type") == "function"]
            names = {tool["function"]["name"] for tool in tools}
            actual = {
                call["function"]["name"] for item in messages for call in item.get("tool_calls", [])
            }
            if not actual or not actual <= names:
                continue
            raw_text = json.dumps([messages, tools], ensure_ascii=False)
            if UNSUITABLE.search(raw_text) or CONTROL.search(raw_text):
                continue
            fit = fitting_prefix(messages, tools, template, tokenizer, allow_excerpt=is_swe)
        except (KeyError, ValueError, TypeError, IndexError):
            counters["invalid"] += 1
            continue
        if fit is None:
            continue
        rendered, tokens, complete, end = fit
        long = tokens >= LONG_TOKENS
        category = "long" if long else "other"
        target = target_long if long else target_other
        if counters[category] >= target:
            continue
        seen.add(task_id)
        counters[category] += tokens
        counters[f"{category}_rows"] += 1
        counters["complete"] += int(complete)
        counters["excerpt"] += int(not complete)
        start = next(item["content"] for item in messages if item["role"] == "user")
        prompt_hash = hashlib.sha256(" ".join(start.split()).encode("utf-8")).hexdigest()
        if is_swe:
            repo = task_id.split(".", 1)[0].replace("__", "/", 1)
        else:
            repo = None
        row = {
            "id": f"agentic-{subdomain}-{row_id}",
            "domain": "agentic",
            "subdomain": subdomain,
            "source": source,
            "license": license_id,
            "format": "chat",
            "text": rendered,
            "tokens": tokens,
            "task_group": f"{publisher}/{task_id}",
            "group_id": f"{publisher}/{task_id}",
            "source_session": row_id,
            "source_publisher": publisher,
            "source_prompt_sha256": prompt_hash,
            "session_excerpt": not complete,
            "tool_results": sum(item["role"] == "tool" for item in messages[:end]),
        }
        if repo:
            row["source_repository"] = f"https://github.com/{repo}"
        rows.append(row)
        if counters["long"] >= target_long and counters["other"] >= target_other:
            break
    print(f"{subdomain}: {dict(counters)}", flush=True)
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input_dir", type=Path)
    parser.add_argument(
        "--output",
        type=Path,
        default=(Path(__file__).resolve().parents[1] / "pools/agentic/agentic.jsonl"),
    )
    parser.add_argument(
        "--model-dir",
        type=Path,
        default=(Path(__file__).resolve().parents[3] / "models/Ergo-EXL3-3.25bpw-HawkBearPig"),
    )
    args = parser.parse_args()
    template = render_environment(args.model_dir / "chat_template.jinja")
    tokenizer = Tokenizer.from_file(str(args.model_dir / "tokenizer.json"))
    rows = build_pool(swe_records(args.input_dir), "coding", 590000, 200000, template, tokenizer)
    rows += build_pool(
        nemotron_records(args.input_dir), "tool_use", 400000, 280000, template, tokenizer
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    staged = args.output.with_suffix(".tmp")
    with staged.open("w", encoding="utf-8", newline="\n") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n")
    staged.replace(args.output)
    print(f"agentic: {len(rows):,} rows, {sum(row['tokens'] for row in rows):,} tokens")


if __name__ == "__main__":
    main()
