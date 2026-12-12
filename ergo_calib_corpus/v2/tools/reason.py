"""Sample CC BY NVIDIA rows, retain only complete conversations fitting Ergo."""

import sys, json, re, requests, hashlib
from pathlib import Path
from tokenizers import Tokenizer

v = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(v.parent / "tools"))
import build

model = next((v.parents[1] / "models").glob("Ergo*"))
tok = Tokenizer.from_file(str(model / "tokenizer.json"))
tpl = build.load_template(model)
dest = v / "pools/reason"
dest.mkdir(parents=True, exist_ok=True)
name = "nvidia/Nemotron-Post-Training-Dataset-v1"
rev = requests.get("https://huggingface.co/api/datasets/" + name, timeout=20).json()["sha"]
seen = set()
for split, goal in [("math", 475000), ("stem", 340000)]:
    d = "nemotron_" + split
    total = 0
    with (dest / (d + ".jsonl")).open("w", encoding="utf8", newline="\n") as f:
        for i in range(7 if split == "math" else 18):
            off = 2012 + i * 27961
            try:
                r = requests.get(
                    "https://datasets-server.huggingface.co/rows",
                    params=dict(dataset=name, config="default", split=split, offset=off, length=50),
                    timeout=25,
                )
                r.raise_for_status()
                for row in r.json()["rows"]:
                    a = row["row"]
                    ms = a["messages"]
                    if a["license"] != "CC BY 4.0" or len(ms) != 2 or row.get("truncated_cells"):
                        continue
                    q, ans = (m["content"].strip() for m in ms)
                    if not 35 <= len(q) <= 8000 or q in seen or len(ans) > 38000:
                        continue
                    if split == "stem" and not re.search(
                        r"voltage|inductor|circuit|electric|magnetic|capacitor|wave|mechanic|forces?|velocity|accelerat|optics|lens|temperature|engineer|thermodynamic|electron|photon|power|resistan|frequency|pressure|momentum|rotation|heat |friction|pendulum|entropy|quantum|energy|torque|probability|oscillat",
                        q,
                        re.I,
                    ):
                        continue
                    if re.search(
                        r"gun|bullet|pathogen|viral|weapon|bacteri|plasmid|primer|culturing|malware|pentest|exploit|phish|warhead|missile|rifle|virus|dna |cancer|genome|hacking|<ctrl|<bos>",
                        q + " " + ans,
                        re.I,
                    ):
                        continue
                    m = re.fullmatch(r"<think>(.*?)</think>(.+)", ans, re.S)
                    if "<think>" in ans and not m:
                        continue
                    msgs = [
                        dict(role="user", content=q),
                        dict(
                            role="assistant",
                            reasoning=m[1].strip() if m else "",
                            content=m[2].strip() if m else ans,
                        ),
                    ]
                    text = build.render_chat(tpl, dict(messages=msgs), {})
                    n = len(tok.encode(text, add_special_tokens=False).ids)
                    if not 300 <= n <= 8192:
                        continue
                    seen.add(q)
                    item = dict(
                        id="nv-" + a["uuid"],
                        domain=d,
                        subdomain=split,
                        source=f"https://huggingface.co/datasets/{name}/tree/{rev}#{split}-{row['row_idx']}",
                        license="CC-BY-4.0",
                        format="chat",
                        tokens=n,
                        text=text,
                        group_id=hashlib.sha256(q.encode()).hexdigest(),
                    )
                    f.write(json.dumps(item, ensure_ascii=False) + "\n")
                    total += n
                print(split, i, total, flush=True)
                if total >= goal:
                    break
            except requests.RequestException as e:
                raise RuntimeError("Source unavailable. Retry later.") from e
