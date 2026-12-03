"""Markdown tables of the sensitivity test (A2) and the orientation ablation (A3).

    python analysis/veins_checks/tables.py

Reads ``results/sensitivity.jsonl`` and ``results/orientation_ablation.jsonl``; writes
``results/sensitivity.md`` and ``results/orientation_ablation.md``. Means are over the
collections that have the row (the number is given).
"""

from __future__ import annotations

import json
from collections import defaultdict

import numpy as np

from common import RESULTS, SPACES, SUBSETS


def sensitivity() -> str:
    t = defaultdict(dict)
    for line in (RESULTS / "sensitivity.jsonl").read_text().splitlines():
        r = json.loads(line)
        t[r["kind"], r["strength"]].setdefault((r["space"], r["binary"]), {})[r["subset"]] = r["one_nna"]
    cols = list(SPACES)
    out = ["### 1-NNA of damaged real veins against undamaged real veins (mean over collections; n = collections)\n",
           "| damage | strength | " + " | ".join(SPACES[c] for c in cols) + " |",
           "|---|---|" + "---|" * len(cols)]
    order = ["none", "remove_minor", "cut", "thicken", "rotate_secondaries"]
    for kind, strength in sorted(t, key=lambda k: (order.index(k[0]), k[1])):
        cells = []
        for c in cols:
            v = t[kind, strength].get(c, {})
            cells.append(f"{np.mean(list(v.values())):.2f} ({len(v)})" if v else "")
        out.append(f"| {kind} | {strength} | " + " | ".join(cells) + " |")
    out.append("\n### Per collection\n")
    for s in SUBSETS:
        out += [f"#### {s}\n", "| damage | strength | " + " | ".join(SPACES[c] for c in cols) + " |", "|---|---|" + "---|" * len(cols)]
        for kind, strength in sorted(t, key=lambda k: (order.index(k[0]), k[1])):
            cells = [f"{t[kind, strength].get(c, {}).get(s):.2f}" if s in t[kind, strength].get(c, {}) else "" for c in cols]
            out.append(f"| {kind} | {strength} | " + " | ".join(cells) + " |")
        out.append("")
    return "\n".join(out)


def ablation() -> str:
    t = defaultdict(dict)
    for line in (RESULTS / "orientation_ablation.jsonl").read_text().splitlines():
        r = json.loads(line)
        t[r["binary"], r["label"]].setdefault(r["variant"], {})[r["subset"]] = r["one_nna"]
    out = []
    for binary, title in ((False, "16 statistics (10 without angles, 11 with the mean angle)"),
                          (True, "11 order-free statistics (5 without angles, 6 with the mean angle)")):
        out += [f"### {title}: mean 1-NNA over collections\n", "| row | full | no angle bins | mean angle | collections |", "|---|---|---|---|---|"]
        for (b, label), v in t.items():
            if b != binary:
                continue
            m = {k: np.mean(list(x.values())) for k, x in v.items()}
            out.append(f"| {label} | {m['full']:.3f} | {m['no_angle']:.3f} | {m['mean_angle']:.3f} | {len(v['full'])} |")
        out.append("")
    return "\n".join(out)


if __name__ == "__main__":
    (RESULTS / "sensitivity.md").write_text(sensitivity())
    (RESULTS / "orientation_ablation.md").write_text(ablation())
    print(ablation())
