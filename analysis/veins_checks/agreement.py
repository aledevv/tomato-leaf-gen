"""A4. Do the feature spaces rank the generator rows the same way?

    python analysis/veins_checks/agreement.py

Sources (copies in ``source/``): real_leaves ``results/veins/heldout_final.jsonl`` (16 and 11
statistics) and ``results/veins/heldout_known_spaces.jsonl`` (botanical, botanical + minor,
DINOv2 grey / binary), the final held-out test, same 500 leaflets per collection. First row per
(label, collection, table, space). The 1-NNA is averaged over the five collections, then the rows
are ranked; Spearman's rho (average ranks for ties, e.g. the rows at 1.00) between two spaces.
Two row sets: ``generators`` = the generators one could use (TPS, colonisation, VeinFlow,
VeinFlow+repair, and in the order-free table Ayub and Benfenati); ``all`` adds the reference rows
built from the real veins (real_coarse, real_coarse_fill, oracle). Also per collection.
Writes ``results/agreement.json``.
"""

from __future__ import annotations

import json

import numpy as np
from scipy.stats import spearmanr

from common import HERE, RESULTS, SUBSETS

GEN = ("tps", "colonization", "VeinFlow", "VeinFlow+repair", "ayub", "benfenati")
REF = ("real_coarse", "real_coarse_fill", "oracle")
PAIRS = (
    (("stats", False), ("botany", False)),
    (("stats", False), ("botany_minor", False)),
    (("stats", False), ("dinov2", False)),
    (("stats", True), ("dinov2", True)),
    (("stats", True), ("botany", True)),  # VLA alone
    (("botany", False), ("dinov2", True)),
)


def rows() -> dict:
    out = {}
    for name in ("heldout_final.jsonl", "heldout_known_spaces.jsonl"):
        for line in (HERE / "source" / name).read_text().splitlines():
            r = json.loads(line)
            key = (r["label"], r["subset"], r.get("space", "stats"), bool(r["binary"]))
            out.setdefault(key, r["one_nna"])
    return out


def main() -> None:
    nna = rows()
    result = []
    for a, b in PAIRS:
        for which, labels in (("generators", GEN), ("all", GEN + REF)):
            have = [lab for lab in labels if all((lab, s, *a) in nna and (lab, s, *b) in nna for s in SUBSETS)]
            if len(have) < 3:
                continue
            xa = [np.mean([nna[lab, s, *a] for s in SUBSETS]) for lab in have]
            xb = [np.mean([nna[lab, s, *b] for s in SUBSETS]) for lab in have]
            rho = spearmanr(xa, xb).statistic
            per = {s: float(spearmanr([nna[lab, s, *a] for lab in have], [nna[lab, s, *b] for lab in have]).statistic)
                   for s in SUBSETS}
            result.append(dict(space_a=f"{a[0]}{'_binary' if a[1] else ''}", space_b=f"{b[0]}{'_binary' if b[1] else ''}",
                               rows=which, labels=have, mean_one_nna_a=dict(zip(have, map(float, xa))),
                               mean_one_nna_b=dict(zip(have, map(float, xb))), spearman=float(rho), per_collection=per))
            print(f"{result[-1]['space_a']:14} vs {result[-1]['space_b']:15} {which:10} n={len(have)} rho={rho:.2f}  "
                  + "  ".join(f"{lab} {p:.2f}/{q:.2f}" for lab, p, q in zip(have, xa, xb)))
    (RESULTS / "agreement.json").write_text(json.dumps(result, indent=1))


if __name__ == "__main__":
    main()
