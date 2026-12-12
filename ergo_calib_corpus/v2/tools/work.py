"""Refresh v2 technical pool from v1 authored/public sources and specific upstream trees."""

from pathlib import Path
import re, sys, requests, concurrent.futures, hashlib, json, yaml, random

v = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(v.parent / "tools"))
import build

model = next((v.parents[1] / "models").glob("Ergo*"))
c = build.Counter(model)
tpl = build.load_template(model)
src = v.parent / "src"
ts = yaml.safe_load((src / "_toolsets.yaml").read_text("utf8"))
dest = v / "pools/work"
dest.mkdir(exist_ok=True, parents=True)
stats = {}


def write(d, items):
    n = 0
    with (dest / (d + ".jsonl")).open("w", encoding="utf8", newline="\n") as f:
        for item in items:
            if not item:
                continue
            chat = item["format"] == "chat"
            text = build.render_chat(tpl, item, ts) if chat else item["text"]
            text = text.replace("\r", "")
            parts = [text] if chat else build.split_raw(text, c, 8192)
            for j, t in enumerate(parts):
                size = c.count(t)
                if not 100 <= size <= 8192:
                    continue
                record = {k: item[k] for k in ("source", "license", "subdomain", "format")}
                record.update(
                    id=item["id"] + "-v2-" + str(j),
                    domain=d,
                    tokens=size,
                    text=t,
                    group_id=item["source"] if item["source"].startswith("http") else item["id"],
                )
                f.write(json.dumps(record, ensure_ascii=False) + "\n")
                n += size
    stats[d] = n
    print(d, n, sum(stats.values()), flush=True)


for d in sorted(
    p.name for p in src.iterdir() if p.is_dir() and not p.name.startswith(("contrast", "lang_"))
):
    write(
        d,
        (
            x
            for path in sorted((src / d).glob("*.yaml"))
            for x in yaml.safe_load(path.read_text("utf8"))
        ),
    )
specs = [
    (
        "linux_drivers",
        "torvalds/linux",
        "GPL-2.0-only",
        r"^Documentation/(driver-api|core-api|devicetree|gpu|i2c|spi|usb|PCI|scheduler)/.*\.rst$",
        66,
    ),
    ("rust_embedded", "rust-embedded/book", "MIT OR Apache-2.0", r"^src/.*\.md$", 65),
    (
        "fpga",
        "YosysHQ/yosys",
        "ISC",
        r"^(docs/source/.*\.rst|passes/(opt|memory|techmap|fsm)/.*\.cc)$",
        48,
    ),
    (
        "rtos",
        "zephyrproject-rtos/zephyr",
        "Apache-2.0",
        r"^(doc/(kernel|hardware|services/pm|build/dts)/.*\.rst|drivers/(adc|i2c|clock_control|spi|uart|gpio)/.*\.c)$",
        59,
    ),
    (
        "numerics",
        "scipy/scipy",
        "BSD-3-Clause",
        r"^scipy/(optimize|integrate|sparse/linalg|interpolate|fft|linalg)/_[a-z0-9_]+\.py$",
        40,
    ),
    (
        "cuda_kernels",
        "NVIDIA/cutlass",
        "BSD-3-Clause",
        r"^(examples/\d+_[^/]+/[^/]+\.cu|include/cutlass/gemm/warp/.*\.h)$",
        45,
    ),
    (
        "pcb_design",
        "KiCad/kicad-source-mirror",
        "GPL-3.0-or-later",
        r"^pcbnew/(drc|router|zone|plot|exporters|connectivity)/[^/]+\.cpp$",
        43,
    ),
    ("riscv", "riscv/riscv-isa-manual", "CC-BY-4.0", r"^src/(unpriv|priv)/.*\.adoc$", 37),
]
for d, repo, license, pattern, limit in specs:
    try:
        r = requests.get(
            "https://api.github.com/repos/" + repo + "/git/trees/HEAD?recursive=1", timeout=50
        )
        r.raise_for_status()
        tree = r.json()
        rev = tree["sha"]
        paths = [
            a["path"]
            for a in tree["tree"]
            if a["type"] == "blob"
            and 2200 <= a["size"] <= 41000
            and re.match(pattern, a["path"])
            and not re.search(
                "security|offsec|exploit|attack|fuzz|malware|vulnerab|/test", a["path"], re.I
            )
        ]
        random.Random(2026).shuffle(paths)

        def get(path):
            try:
                r = requests.get(
                    f"https://raw.githubusercontent.com/{repo}/{rev}/{path}", timeout=20
                )
                r.raise_for_status()
                text = r.content.decode()
                return dict(
                    id=d + "-" + hashlib.sha1(path.encode()).hexdigest()[:16],
                    subdomain=path.split("/")[1],
                    format="raw",
                    source=f"https://github.com/{repo}/blob/{rev}/{path}",
                    text=text,
                    license=license,
                )
            except Exception as e:
                print(path, e)

        with concurrent.futures.ThreadPoolExecutor(6) as pool:
            write(d, pool.map(get, paths[:limit]))
    except Exception as e:
        print(d, e, flush=True)
