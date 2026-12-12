"""Optional source refresh. Analyse public fixtures in memory. Never execute them."""

from collections import Counter, defaultdict
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import hashlib, json, math, re, statistics as st, struct, xml.etree.ElementTree as ET
import requests, yaml

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"


def save(domain, name, items):
    out = SRC / domain / (name + ".yaml")
    out.parent.mkdir(exist_ok=True)
    assert items
    out.write_bytes(yaml.safe_dump(items, sort_keys=False, allow_unicode=True, width=100).encode())
    print(out.name, domain, len(items))


def get(url):
    r = requests.get(url, timeout=35)
    r.raise_for_status()
    return r.content


def chat(key, sub, msgs, source="authored-codex", license="CC0-1.0", **kw):
    return dict(
        id=key,
        subdomain=sub,
        source=source,
        license=license,
        format="chat",
        messages=[
            dict(role=["user", "assistant"][i % 2], content=m) if isinstance(m, str) else m
            for i, m in enumerate(msgs)
        ],
        **kw,
    )


def ctf():
    items = []

    def fetch(repo, rev, path):
        url = f"https://github.com/{repo}/blob/{rev}/{path}"
        return url, get(
            url.replace("github.com", "raw.githubusercontent.com").replace("/blob/", "/")
        )

    def add(sub, key, link, body):
        items.append(
            dict(
                id="bench-" + key,
                subdomain=sub,
                source=link,
                license="Factual measurements",
                format="raw",
                text=body.strip() + "\n",
            )
        )

    repo = "Keysight/Rhme-2017"
    rev = "c9aeadd99502cbfe5db32e186cd2024721ded770"
    board, b = fetch(repo, rev, "pcb-schematics/riscurino-1.0.brd")
    root = ET.fromstring(b)
    el = {e.get("name"): e for e in root.findall(".//elements/element")}
    nets = {s.get("name"): s for s in root.findall(".//signals/signal")}
    pins = defaultdict(dict)
    groups = defaultdict(list)
    for name, s in nets.items():
        for ref in s.findall("contactref"):
            pins[ref.get("element")][ref.get("pad")] = name
        tag = next(
            (
                v
                for v, pat in [
                    ("supply", r"GND|\+|V|3V"),
                    ("CAN", "CAN"),
                    ("analog", "A"),
                    ("digital", "D"),
                    ("unnamed", r"N\$"),
                ]
                if re.match(pat, name)
            ),
            "serial_clock_debug",
        )
        groups[tag].append(name)

    def dist(w):
        d = math.hypot(*(float(w.get(k + "2")) - float(w.get(k + "1")) for k in "xy"))
        a = math.radians(abs(float(w.get("curve", 0))))
        return d * a / (2 * math.sin(a / 2)) if a else d

    def length(s):
        return sum(map(dist, s.findall("wire")))

    for tag, names in groups.items():
        lines = [
            "RHme3 / Riscurino 1.0 | EAGLE routing audit | " + tag,
            "net,contacts,segments,via_count,pours,L1_mm,L16_mm,min_width_mm,max_width_mm",
            "",
        ]
        for name in names:
            s = nets[name]
            wires = s.findall("wire")
            widths = [float(w.get("width")) for w in wires]
            layer = [sum(dist(w) for w in wires if w.get("layer") == l) for l in ("1", "16")]
            lines.append(
                f"{name},{len(s.findall('contactref'))},{len(wires)},{len(s.findall('via'))},{len(s.findall('polygon'))},{layer[0]:.4f},{layer[1]:.4f},{min(widths):g},{max(widths):g}"
            )
        longest = max(names, key=lambda n: length(nets[n]))
        lines += [
            "",
            f"Largest sum of routed segments in this group: {longest} ({length(nets[longest]):.3f} mm).",
            "Lengths follow wire centerlines including arcs. Copper pours, via barrels and pad areas are excluded. On a branched net this aggregates all branches. Use a specific source and sink before estimating propagation time.",
        ]
        add("riscurino_routing", "routes-" + tag, board, "\n".join(lines))
    for tag, pattern, question in [
        (
            "controllers",
            "U[1234]$",
            "Which footprints should I cross-check against the placement drawing before assigning CAN channel numbers?",
        ),
        (
            "clock",
            "Y|D|IC|R|SJ",
            "Build a parts checklist for the clock, regulation, diode and resistor population. Keep value strings verbatim.",
        ),
        (
            "capacitors",
            "C[0-9]",
            "Group the capacitor placements by their connected nets. Flag any values that need part specifications before ordering.",
        ),
        (
            "connectors",
            "J|X|PW|IO|AD|ICSP",
            "List the connector and header candidates including power and indicator references. Distinguish pin labels from net names.",
        ),
    ]:
        lines = []
        for n, e in el.items():
            if not re.match(pattern, n):
                continue
            lines.append(
                f"{n} {e.get('package')} value={e.get('value') or '(blank)'} x={e.get('x')} y={e.get('y')} {e.get('rot', 'R0')} | "
                + " ".join(f"{k}={v}" for k, v in sorted(pins[n].items()))
            )
        if tag == "capacitors":
            lines.sort(key=lambda l: l.split("|")[1])
        add(
            "riscurino_assembly",
            "parts-" + tag,
            board,
            "RHme3 / Riscurino PCB review\n"
            + question
            + "\n\nElement origins in mm; EAGLE rotation. Only assigned pad=net pairs appear.\n"
            + "\n".join(lines)
            + "\nPlacement data alone cannot confirm fitted components, tolerance, voltage rating or board revisions in the field.",
        )
    for i, (a, c) in enumerate(
        [
            ("CAN1_H", "CAN1_L"),
            ("CAN2_H", "CAN2_L"),
            ("TX/PC3", "RX/PC2"),
            ("D2/SDA/PC0", "D3/SCL/PC1"),
            ("CAN1_INT", "CAN2_INT"),
            ("CAN1_STBY", "CAN2_STBY"),
            ("CAN1_RST", "CAN2_RST"),
            ("MISO/PC6", "D12/MISO/PD6"),
            ("SCK/PC7", "D13/SCK/PD7"),
        ]
    ):
        rows = []
        for name in (a, c):
            for j, w in enumerate(nets[name].findall("wire")):
                rows.append(
                    f"{name:14s} {j:02} {w.get('layer'):>2} {w.get('width'):>7} {dist(w):9.5f}"
                )
        x, y = [length(nets[n]) for n in (a, c)]
        items.append(
            chat(
                "riscurino-compare-" + str(i),
                "pcb_metrology",
                [
                    "Riscurino 1.0, RHme3. Compare the two route totals in this board extract. Report absolute delta in mm to two decimals.\nnet            id  layer width_mm length_mm\n"
                    + "\n".join(rows),
                    f"{a} totals {x:.3f} mm and {c} totals {y:.3f} mm. The absolute difference is {abs(x - y):.2f} mm.",
                    "Does that give the electrical skew?"
                    if i < 2
                    else "Can I call that a timing margin?",
                    "No. The table sums wires on each net. Trace the relevant pin-to-pin paths, account for layer stackup, transitions, loads and driver characteristics, and compare receiver crossing times under the specified operating conditions.",
                ],
                board,
                "Factual measurements",
            )
        )

    # Count Intel HEX record types, intervals and packing only. Never export firmware contents.
    def hex_stats(t):
        repo, rev, path = t
        url, data = fetch(repo, rev, path)
        spans = []
        counts = Counter()
        base = 0
        for line in data.splitlines():
            if not line.strip():
                continue
            assert line.startswith(b":")
            r = bytes.fromhex(line[1:].decode())
            assert len(r) == r[0] + 5 and sum(r) % 256 == 0
            kind = r[3]
            counts[kind] += 1
            if kind in (2, 4):
                base = int.from_bytes(r[4:6], "big") << (4 if kind == 2 else 16)
            if kind == 0:
                start = base + int.from_bytes(r[1:3], "big")
                spans.append((start, start + r[0]))
        assert counts[1] == 1 and kind == 1
        spans.sort()
        total = sum(b - a for a, b in spans)
        gaps = [s[0] - p[1] for p, s in zip(spans, spans[1:])]
        assert min(gaps) >= 0
        return url, dict(
            file=Path(path).name,
            sha256=hashlib.sha256(data).hexdigest(),
            archive_bytes=len(data),
            records_by_type=dict(counts),
            data_bytes=total,
            first=hex(spans[0][0]),
            end_exclusive=hex(spans[-1][1]),
            gaps=sum(g > 0 for g in gaps),
            hole_bytes=sum(gaps),
            record_sizes=dict(Counter(b - a for a, b in spans)),
        )

    repo = "Keysight/Rhme-2016"
    rev = "b8edc5c6c686010fe042c4fcbeccad5b49293b7c"
    paths = [
        t["path"]
        for t in json.loads(
            get(f"https://api.github.com/repos/{repo}/git/trees/{rev}?recursive=1")
        )["tree"]
        if t["path"].endswith(".hex")
    ]
    assert len(paths) == 15
    jobs = [
        ("Keysight/RHme-2015", "2c9da0207683170bfaf78cdb9827c5712c0b36ae", "binary/ctf.hex")
    ] + [(repo, rev, p) for p in paths]
    with ThreadPoolExecutor(5) as pool:
        for i, (url, stats) in enumerate(pool.map(hex_stats, jobs)):
            series = "RHme2 2016" if i else "RHme+ 2015"
            add(
                "intel_hex",
                "hex-" + Path(stats["file"]).stem,
                url,
                series
                + " / Intel HEX intake\nRecord byte counts and checksums verified. End of file present. Sizes refer to data records only unless labeled archive.\n"
                + json.dumps(stats, indent=2),
            )
    url, data = fetch(
        "Keysight/python-trsfile",
        "3da6bcea8babbf641e796c1ed2742baec85a1a63",
        "tests/data/90x500xfloat.trs",
    )
    hdr = {}
    pos = 0
    while True:
        k, n = data[pos : pos + 2]
        assert n < 128
        pos += 2
        hdr[k] = data[pos : pos + n]
        pos += n
        if k == 95:
            break
    nt, ns, coding, meta, title = [int.from_bytes(hdr[i], "little") for i in range(65, 70)]
    assert (nt, ns, coding) == (90, 500, 20)
    stride = ns * 4 + meta + title
    assert pos + nt * stride == len(data)
    traces = [struct.unpack_from("<500f", data, pos + i * stride + meta + title) for i in range(nt)]
    items.append(
        chat(
            "trs-layout",
            "trs_reader",
            [
                f"Can you sanity check a Riscure Inspector TRS fixture? File size {len(data)} bytes, first trace offset {pos}. NT={nt}, NS={ns}, SC=0x14 (float32), DS={meta}, TS={title}.",
                f"The fixed record is {title} title bytes + {meta} parameter bytes + {ns} × 4 sample bytes = {stride} bytes. {pos} + {nt} × {stride} = {len(data)}. The file length is consistent.",
                "I want only the last sample vector without mapping the file.",
                f"Seek to byte {pos + (nt - 1) * stride + meta + title} and read 2000 bytes.\n\n    f.seek({pos + (nt - 1) * stride + meta + title})\n    samples = struct.unpack('<500f', f.read(2000))\n\nAs a cross-check its mean is {st.mean(traces[-1]):.6f}. The fixed stride applies to this file. Parse each new header before reusing it.",
            ],
            url,
            "Factual measurements",
        )
    )
    for i in range(0, nt, 15):
        lines = [
            "Keysight / Riscure Inspector • 90x500xfloat.trs • fixture regression statistics",
            "trace_id,min,max,mean,population_sd,rms,peak_to_peak,abs_peak_index",
        ]
        for j in range(i, i + 15):
            t = traces[j]
            lines.append(
                f"{j},"
                + ",".join(
                    f"{v:.5f}"
                    for v in [
                        min(t),
                        max(t),
                        st.mean(t),
                        st.pstdev(t),
                        math.sqrt(st.mean(x * x for x in t)),
                        max(t) - min(t),
                    ]
                )
                + ","
                + str(max(range(ns), key=lambda k: abs(t[k])))
            )
        lines.append(
            "Zero-based indices. Raw numerical units. Do not infer a physical sample rate or a device characteristic from a library test file."
        )
        add("trs_statistics", "trs-" + str(i), url, "\n".join(lines))
    repo = "google/google-ctf"
    rev = "3aae686bc6fc976304c7d50b9c3b6b6ada3613a7"
    tree = json.loads(get(f"https://api.github.com/repos/{repo}/git/trees/{rev}?recursive=1"))
    assert not tree["truncated"]
    events = defaultdict(list)
    for t in tree["tree"]:
        key = "/".join(t["path"].split("/")[:3])
        if t["type"] == "blob" and key.split("/")[-1] in {
            "hardware-avr",
            "hardware-basics",
            "hardware-registers",
            "hardware-engraver",
            "hardware-iliketrains",
            "hardware-weather",
            "2017-finals-re-slotmachine",
            "reversing-gpurtl",
            "hardware-remotecontrol",
        }:
            events[key].append(t)
    for key, files in events.items():
        add(
            "google_ctf",
            "gctf-" + key.split("/")[-1],
            f"https://github.com/{repo}/tree/{rev}/{key}",
            "Google CTF archive / "
            + key
            + "\nInventory by Git blob size. Counts include copies and symlinks as stored.\n"
            + "\n".join(f"{t['size']:10d}  {t['path'][len(key) + 1 :]}" for t in files)
            + f"\n{len(files)} entries, {sum(t['size'] for t in files)} bytes. Unique blob IDs: {len(set(t['sha'] for t in files))}.",
        )
    save("hardware_ctf", "field_measurements", items)


if __name__ == "__main__":
    ctf()
