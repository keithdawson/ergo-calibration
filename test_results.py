import csv
import json
from pathlib import Path
import unittest
import numpy as np
from analyze import analyze

root = Path(__file__).resolve().parent / "results"


class Results(unittest.TestCase):
    def test_reference(self):
        path = root / "v1/routes.npz"
        with np.load(path, allow_pickle=False) as data:
            self.assertEqual(data["tokens"].sum(), 930570)
            self.assertEqual(data["tokens"][data["keep"], 1].sum(), 154450)
            self.assertEqual(data["tool_tokens"].tolist(), [7608, 2098])
            self.assertEqual(data["keep"].sum(), 19)
        summary, domains = analyze(path, [32, 64, 96, 128])
        for name, rows in [("summary", summary), ("domains", domains)]:
            with (root / "v1" / f"{name}.csv").open(encoding="utf8") as f:
                expected = list(csv.DictReader(f))
            self.assertEqual(len(rows), len(expected))
            for row, want in zip(rows, expected):
                for k, v in row.items():
                    if isinstance(v, str):
                        self.assertEqual(v, want[k])
                    else:
                        self.assertAlmostEqual(v, float(want[k]), places=10)
        self.assertAlmostEqual(summary[1]["keep_holdout"], 0.08580567895314593)
        self.assertAlmostEqual(summary[1]["tool_full"], 0.094931361, places=7)
        self.assertTrue(
            all(a["keep_holdout"] <= b["keep_holdout"] for a, b in zip(summary, summary[1:]))
        )
        self.assertAlmostEqual(analyze(path, [256])[0][0]["tool_holdout"], 1)

    def test_long_run(self):
        folder = root / "v2"
        path = folder / "routes.npz"
        manifest = json.loads((folder / "fit.json").read_text())
        baseline = json.loads((folder / "baseline.json").read_text())
        self.assertEqual(baseline["_all"]["tokens"], 5497034)
        with np.load(path, allow_pickle=False) as data:
            self.assertEqual(
                set(data.files), {"domains", "keep", "tokens", "mass", "tool_mass", "tool_tokens"}
            )
            self.assertEqual(data["mass"].shape, (63, 90, 2, 256))
            self.assertEqual(data["tool_tokens"].tolist(), [47731, 8473])
            self.assertEqual(data["tokens"][data["keep"], 1].sum(), 848595)
            self.assertEqual(data["keep"].sum(), 38)
            self.assertEqual(data["domains"].tolist(), sorted(manifest["domains"]))
            for d, counts in zip(data["domains"], data["tokens"]):
                meta = manifest["domains"][d]
                self.assertEqual(counts.sum(), meta["tokens"])
                self.assertEqual(baseline[d]["tokens"], meta["tokens"] - meta["rows"])
        summary, domains = analyze(path, [32, 64, 96, 128])
        self.assertAlmostEqual(summary[1]["keep_holdout"], 0.10219416705532561)
        self.assertAlmostEqual(summary[1]["tool_holdout"], 0.14364158259883714)
        for name, rows in [("summary", summary), ("domains", domains)]:
            with (folder / f"{name}.csv").open(encoding="utf8") as f:
                for actual, expected in zip(rows, csv.DictReader(f), strict=True):
                    for field, value in actual.items():
                        if isinstance(value, str):
                            self.assertEqual(value, expected[field])
                        else:
                            self.assertAlmostEqual(value, float(expected[field]), places=10)

    def test_manifests(self):
        for split, n in [("fit", 5500000), ("eval", 877611)]:
            m = json.loads((root / "v2" / f"{split}.json").read_text())
            self.assertEqual(len(m["domains"]), 90)
            self.assertEqual(m["domains"]["lang_ja"]["group"], "protected")
            self.assertEqual(m["totals"]["tokens"], n)
            for field in ["groups", "buckets", "domains"]:
                self.assertEqual(sum(i["tokens"] for i in m[field].values()), n)
                self.assertEqual(sum(i["rows"] for i in m[field].values()), m["totals"]["rows"])
