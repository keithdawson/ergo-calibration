"""Measure the pinned Google CTF Slot Machine board. KiCad v4 line format only."""

from field_data import get, save, chat
import re, math
from collections import Counter, defaultdict


def run():
    path = "google/google-ctf/3aae686bc6fc976304c7d50b9c3b6b6ada3613a7/2017/finals/2017-finals-re-slotmachine/pcb/slot_machine.kicad_pcb"
    link = "https://github.com/" + path.replace("/3aae", "/blob/3aae")
    board = get("https://raw.githubusercontent.com/" + path).decode()
    assert "(version 4)" in board
    modules = Counter(re.findall(r"\(module (\S+)", board))
    vias = len(re.findall(r"\(via \(at ", board))
    lengths = defaultdict(list)
    for line in board.splitlines():
        if not line.strip().startswith("(segment "):
            continue
        x1, y1, x2, y2, width, layer, net = re.fullmatch(
            r"\(segment \(start (\S+) (\S+)\) \(end (\S+) (\S+)\) \(width (\S+)\) \(layer (\S+)\) \(net (\d+)\).*\)",
            line.strip(),
        ).groups()
        lengths[layer, width, int(net)].append(
            math.dist((float(x1), float(y1)), (float(x2), float(y2)))
        )
    count = sum(map(len, lengths.values()))
    assert count + vias == 167 and sum(modules.values()) == 20
    table = "layer,width_mm,net_id,n_segments,sum_mm\n" + "\n".join(
        f"{l},{w},{n},{len(xs)},{sum(xs):.4f}" for (l, w, n), xs in sorted(lengths.items())
    )
    sums = {
        l: sum(sum(v) for (layer, _, _), v in lengths.items() if l == layer)
        for l in ("F.Cu", "B.Cu")
    }
    items = [
        chat(
            "slot-copper",
            "kicad_metrology",
            [
                "Google CTF 2017 finals, Slot Machine rev 1. Which layer carries more cumulative segment length? Ignore vias and filled zones.\n"
                + table,
                "Front: %.2f mm. Back: %.2f mm. %s carries more routed length."
                % (sums["F.Cu"], sums["B.Cu"], max(sums, key=sums.get)),
                "Can I use that as the fraction of copper coverage?",
                "No. Coverage requires the union of the copper shapes clipped to the board outline on each layer. Include pads, pours and annular rings. Overlapping segment ends would otherwise count twice.",
            ],
            link,
            "Factual measurements",
        ),
        chat(
            "slot-footprints",
            "kicad_metrology",
            [
                "Google CTF Slot Machine. I am migrating a pcbnew 4 board. The summary says 20 modules and 167 tracks. My parser sees %d segments and %d via. Do the counts reconcile? Give the footprint tally as well.\n"
                % (count, vias)
                + "\n".join(f"{n} x {s}" for s, n in sorted(modules.items())),
                f"The {count} segments plus {vias} via account for all 167 track items. The {len(modules)} distinct footprint names account for {sum(modules.values())} placements.",
                "Is that the number of unique BOM lines?",
                "No. Capacitors can share a land pattern while differing in capacitance or voltage rating. Group the component values and approved part numbers, then check assembly variants and unpopulated positions.",
            ],
            link,
            "Factual measurements",
        ),
    ]
    save("hardware_ctf", "kicad", items)


if __name__ == "__main__":
    run()
