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

    def test_manifests(self):
        for split, n in [("fit", 5500000), ("eval", 877611)]:
            m = json.loads((root / "v2" / f"{split}.json").read_text())
            self.assertEqual(len(m["domains"]), 90)
            self.assertEqual(m["domains"]["lang_ja"]["group"], "protected")
            self.assertEqual(m["totals"]["tokens"], n)
            for field in ["groups", "buckets", "domains"]:
                self.assertEqual(sum(i["tokens"] for i in m[field].values()), n)
                self.assertEqual(sum(i["rows"] for i in m[field].values()), m["totals"]["rows"])
