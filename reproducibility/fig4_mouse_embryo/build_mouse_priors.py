"""Build and validate the forced developmental-gene panel for MOSTA."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from dynast.data.real_mouse import _common_genes, e16_domain_vocabulary
from dynast.utils import results_dir


FORCED_GENES = [
    "Alb", "Afp", "Hbb-bh1", "Hba-x", "Hnf4a",
    "Sox2", "Pax6", "Neurod1", "Foxg1",
    "Nppa", "Myh6", "Tnnt2", "Nkx2-5",
    "Sox9", "Col2a1", "Runx2", "Sp7",
    "Krt5", "Krt14", "Krt15",
]


def build_priors(out_dir=None):
    out_dir = Path(out_dir or results_dir("04-mouse-embryo", "20260724b-mouse-embryo"))
    out_dir.mkdir(parents=True, exist_ok=True)
    common = set(_common_genes())
    present = [gene for gene in FORCED_GENES if gene in common]
    missing = [gene for gene in FORCED_GENES if gene not in common]
    gene_path = out_dir / "force_genes_mouse.txt"
    gene_path.write_text("\n".join(FORCED_GENES) + "\n")
    summary = {
        "requested": FORCED_GENES,
        "present": present,
        "missing": missing,
        "hit_rate": len(present) / len(FORCED_GENES),
        "common_gene_count": len(common),
        "e16_domain_vocabulary": e16_domain_vocabulary(),
        "e16_domain_count_without_cavity": len(e16_domain_vocabulary()),
        "force_genes_file": str(gene_path),
    }
    with (out_dir / "mouse_priors.json").open("w") as handle:
        json.dump(summary, handle, indent=2)
    print(json.dumps(summary, indent=2))
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", default=None)
    args = parser.parse_args()
    build_priors(args.out_dir)


if __name__ == "__main__":
    main()
