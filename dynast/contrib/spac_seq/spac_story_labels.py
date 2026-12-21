"""Shared paper-based labels for the 12 SPAC niche IDs."""
from __future__ import annotations

NICHE_LABELS = {
    0: "N1 Mesenchymal transition",
    1: "N2 Macrophage interaction",
    2: "N3 Vessel generation",
    3: "N4 Parenchyma antigen presentation",
    4: "N5 Fibrosis in tumor core",
    5: "N6 Myofibril",
    6: "N7 Basement breakdown",
    7: "N8 Hypoxia fibroblasts",
    8: "N9 Hyaluronic acid metabolism",
    9: "N10 Fibroblasts interaction",
    10: "N11 Margin antigen presentation",
    11: "N12 Hypoxia tumor core",
}


def niche_label(domain: int) -> str:
    """Return a paper label; keep an explicit fallback for stray domains."""
    return NICHE_LABELS.get(int(domain), f"Unmapped niche {int(domain)}")


__all__ = ["NICHE_LABELS", "niche_label"]
