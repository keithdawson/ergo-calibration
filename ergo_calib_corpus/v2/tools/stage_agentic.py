"""Download and verify the five public inputs used for the agentic pool."""

import hashlib
import argparse
from pathlib import Path
import requests
from agentic_build import SWE, SWE_REVISION, NEMOTRON, NEMOTRON_REVISION

hashes = {
    1: "2d3a4fcdb89bf4ec4485a1abc41d92645a446d115705cbe882dd5fe148afec3a",
    2: "13a95587cfc2fac8e2d6130b25167c02362add1cf969888574328a49dc8ad319",
    4: "e41ffbd3f9d1571917ac5b9f4d0108ded4799d9776f597a054203467135a5715",
    5: "487a3a6bc8d00c4d2e6ace23da10a82c03349ada8b0f6758d5abf8c7f7fa61d4",
}
head_hash = "c1fbdd981bd104797815633a9f2f50e3665f8791d1c3004060543e4cbe1e833f"


def stage(path, remote, expected, limit=None):
    if path.exists():
        with path.open("rb") as f:
            if hashlib.file_digest(f, "sha256").hexdigest() != expected:
                raise ValueError(f"Unexpected local input {path}")
        return
    headers = {"Range": f"bytes=0-{limit - 1}"} if limit else {}
    tmp = path.with_suffix(".partial")
    with requests.get(
        "https://huggingface.co/datasets/" + remote, headers=headers, stream=True, timeout=90
    ) as res:
        res.raise_for_status()
        if limit and res.status_code != 206:
            raise RuntimeError("Server did not honor range")
        checksum = hashlib.sha256()
        with tmp.open("wb") as f:
            for chunk in res.iter_content(1 << 20):
                f.write(chunk)
                checksum.update(chunk)
    if checksum.hexdigest() != expected:
        raise ValueError(f"Checksum mismatch for {path}")
    tmp.replace(path)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("folder", type=Path)
    folder = ap.parse_args().folder
    folder.mkdir(exist_ok=True, parents=True)
    for shard, h in hashes.items():
        stage(
            folder / f"swe-smith-tool-{shard:02}.parquet",
            f"{SWE}/resolve/{SWE_REVISION}/data/tool-{shard:05}-of-00008.parquet",
            h,
        )
    stage(
        folder / "nemotron-v2-tools-head.jsonl",
        f"{NEMOTRON}/resolve/{NEMOTRON_REVISION}/data/tool_calling.jsonl",
        head_hash,
        100663296,
    )
    print("All five inputs verified.")
