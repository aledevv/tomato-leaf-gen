"""A1. Per-statistic W1 / real std of the final held-out vein table, both statistic sets.

    python analysis/veins_checks/per_statistic.py

Source: ``source/heldout_final.jsonl``, a copy of real_leaves ``results/veins/heldout_final.jsonl``
(the final held-out run of 17-18 Oct 2026, ``results/veins/heldout_final.sh``; VeinFlow+repair
rows appended by ``heldout_repair.sh`` on 26 Oct). ``veins.metrics.compare`` already wrote every
``w1_<stat>`` there; ``expected/veins.json`` of tomato-leaf-gen kept only ``w1_mean``. Rows repeat
(the launcher re-ran the baselines): the first row per (label, subset, table) is kept, as in the
thesis tables (the repeats are identical, checked below). No number is recomputed here except the
mean over the five collections.
Writes ``results/per_statistic.json`` and ``results/per_statistic.md``.
"""

from __future__ import annotations

import json

import numpy as np

from common import HERE, RESULTS, SUBSETS
from leafgen.veins.metrics import BINARY, FINE, NAMES

LABELS = ("ideal", "VeinFlow", "VeinFlow+repair", "tps", "colonization", "ayub", "benfenati", "oracle")
STATS16 = (*NAMES, *FINE)


def main() -> None:
    rows, repeats = {}, 0
    for line in (HERE / "source/heldout_final.jsonl").read_text().splitlines():
        r = json.loads(line)
        key = (r["label"], r["subset"], r["binary"])
        if key in rows:
            same = all(abs(rows[key][k] - r[k]) < 1e-12 for k in r if k.startswith(("w1_", "one_nna")))
            assert same, key
            repeats += 1
            continue
        rows[key] = r
    out = {"source": "real_leaves results/veins/heldout_final.jsonl", "repeats_identical": repeats, "tables": {}}
    md = []
    for binary, names, title in ((False, STATS16, "16 statistics"), (True, BINARY, "11 order-free statistics")):
        table = {}
        for label in LABELS:
            per = [rows.get((label, s, binary)) for s in SUBSETS]
            if not any(per):
                continue
            have = [p for p in per if p]
            table[label] = {
                "n_subsets": len(have),
                "one_nna_mean": float(np.mean([p["one_nna"] for p in have])),
                "w1_mean": float(np.mean([p["w1_mean"] for p in have])),
                "per_subset": {s: {k: p[k] for k in p if k.startswith(("w1_", "one_nna"))} for s, p in zip(SUBSETS, per) if p},
                **{f"w1_{k}": float(np.mean([p[f"w1_{k}"] for p in have])) for k in names},
            }
        out["tables"][title] = table
        md += [f"### {title} (W1 / real std, mean over collections)\n",
               "| statistic | " + " | ".join(table) + " |",
               "|---|" + "---|" * len(table)]
        for k in names:
            md.append(f"| {k} | " + " | ".join(f"{t[f'w1_{k}']:.2f}" for t in table.values()) + " |")
        md.append("| **mean** | " + " | ".join(f"{t['w1_mean']:.2f}" for t in table.values()) + " |")
        md.append("| 1-NNA | " + " | ".join(f"{t['one_nna_mean']:.3f}" for t in table.values()) + " |")
        md.append("| collections | " + " | ".join(str(t["n_subsets"]) for t in table.values()) + " |\n")
        if "tps" in table:
            vf, tps = table["VeinFlow"], table["tps"]
            sep = sorted(names, key=lambda k: vf[f"w1_{k}"] - tps[f"w1_{k}"])
            out[f"veinflow_minus_tps_{'binary' if binary else 'orders'}"] = {k: vf[f"w1_{k}"] - tps[f"w1_{k}"] for k in sep}
    (RESULTS / "per_statistic.json").write_text(json.dumps(out, indent=1))
    (RESULTS / "per_statistic.md").write_text("\n".join(md))
    print("\n".join(md))
    for k in ("veinflow_minus_tps_orders", "veinflow_minus_tps_binary"):
        print(k, {a: round(b, 2) for a, b in out[k].items()})


if __name__ == "__main__":
    main()
