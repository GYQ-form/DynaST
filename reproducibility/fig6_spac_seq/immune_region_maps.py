#!/usr/bin/env python3
"""Render Day 4, 7, and 10 spatial niche and immune functional region maps for SPAC-seq tumors (Fig. 6a,b)."""
from __future__ import annotations

import argparse
import hashlib
import json
import re
from datetime import datetime, timezone
from html import escape
from html.parser import HTMLParser
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
import numpy as np
import pandas as pd
from PIL import Image

from dynast.utils import repo_root, results_dir


RUN = "20261123a-spac-nmf-biological-reannotation"
DAYS = (4, 7, 10)
CLASSES = {
    "Immune activation": {1, 3, 10},
    "Immune suppression": {0, 6, 7, 11},
    "Fibrosis": {2, 4, 5, 8, 9},
}
COLORS = {
    "Immune activation": "#168D80",
    "Immune suppression": "#C24D76",
    "Fibrosis": "#CFD3D8",
}
BACKGROUND = "#E7EAEE"
FIGURES = [
    ("Supplementary Fig. 18a", "01_functional_regions_rep1", None,
     "Immune functional regions | rep1", ""),
    ("Supplementary Fig. 18b", "01_immune_activation_rep1", "Immune activation",
     "Immune activation | rep1", ""),
    ("Supplementary Fig. 18c", "01_immune_suppression_rep1", "Immune suppression",
     "Immune suppression | rep1", ""),
]
START = "<!-- REP1 IMMUNE REGION MAPS START -->"
END = "<!-- REP1 IMMUNE REGION MAPS END -->"


def sha(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def replace_block(text: str, body: str, before: str | None = None) -> str:
    block = f"{START}\n{body.rstrip()}\n{END}"
    if START in text:
        assert END in text
        prefix, tail = text.split(START, 1)
        return prefix + block + tail.split(END, 1)[1]
    if before and before in text:
        return text.replace(before, block + "\n" + before, 1)
    return text.rstrip() + "\n\n" + block + "\n"


def load_frames(out: Path) -> tuple[pd.DataFrame, pd.DataFrame, list[Path]]:
    annotation_path = out / "tables/niche_annotations.csv"
    annotations = pd.read_csv(annotation_path)
    assert not annotations.niche_id.duplicated().any()
    assert set(annotations.niche_id) == set(range(12))
    assert set(annotations.paper_functional_class) == set(CLASSES)
    for label, expected in CLASSES.items():
        actual = set(annotations.loc[annotations.paper_functional_class.eq(label), "niche_id"])
        assert actual == expected, (label, actual, expected)
    assert annotations.paper_niche.eq("N" + (annotations.niche_id + 1).astype(str)).all()
    annotations["class_color"] = annotations.paper_functional_class.map(COLORS)
    parts, paths = [], [annotation_path]
    for day in DAYS:
        path = out / f"tables/spatial_Day{day}_rep1.csv"
        frame = pd.read_csv(path, usecols=["bin100", "x", "y", "niche_id"],
                            dtype={"bin100": str}, float_precision="round_trip")
        assert not frame.isna().any().any(), path
        assert not frame.bin100.duplicated().any(), path
        assert np.isfinite(frame[["x", "y", "niche_id"]]).all().all(), path
        assert frame.niche_id.eq(frame.niche_id.astype(int)).all(), path
        frame["niche_id"] = frame.niche_id.astype(int)
        assert set(frame.niche_id).issubset(set(annotations.niche_id)), path
        frame = frame.merge(annotations, on="niche_id", how="left", validate="many_to_one", sort=False)
        frame.insert(0, "replicate", "rep1")
        frame.insert(0, "day", day)
        frame.insert(0, "sample", f"Day{day}_rep1")
        parts.append(frame)
        paths.append(path)
    return pd.concat(parts, ignore_index=True), annotations, paths


def members(label: str) -> str:
    return ", ".join(f"N{n + 1}" for n in sorted(CLASSES[label]))


def draw_panel(ax, frame: pd.DataFrame, focus: str | None, limits) -> None:
    if focus is None:
        ax.scatter(frame.x, frame.y, c=frame.class_color, marker="s", s=3.0, linewidths=0)
    else:
        ax.scatter(frame.x, frame.y, c=BACKGROUND, marker="s", s=3.0, linewidths=0)
        selected = frame[frame.paper_functional_class.eq(focus)]
        ax.scatter(selected.x, selected.y, c=COLORS[focus], marker="s", s=3.0, linewidths=0)
    # Match the existing niche atlas: native x/y, y increasing upwards.
    ax.set_xlim(limits[0], limits[1])
    ax.set_ylim(limits[2], limits[3])
    ax.set_aspect("equal")
    ax.set_axis_off()
    ax.set_title(f"Day {int(frame.day.iloc[0])}", fontsize=13, pad=9)


def save_figure(fig, out: Path, stem: str) -> list[Path]:
    paths = []
    for extension in ("png", "svg"):
        path = out / f"figures/{stem}.{extension}"
        path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(path, dpi=300, bbox_inches="tight", facecolor="white")
        paths.append(path)
    plt.close(fig)
    return paths


def plot_standalone_legend(out: Path) -> list[Path]:
    """Export the combined map legend with editable text and a transparent background."""
    plt.rcParams.update({"font.family": "DejaVu Sans", "svg.fonttype": "none", "font.size": 11})
    fig = plt.figure(figsize=(8, 1))
    handles = [Patch(facecolor=COLORS[label], label=f"{label}\n{members(label)}")
               for label in CLASSES]
    legend = fig.legend(handles=handles, loc="center", ncol=3, frameon=False, fontsize=10)
    fig.canvas.draw()
    bounds = legend.get_window_extent(fig.canvas.get_renderer()).transformed(fig.dpi_scale_trans.inverted())
    paths = []
    for extension in ("svg", "png"):
        path = out / f"figures/01_functional_regions_rep1_legend.{extension}"
        path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(path, dpi=300, bbox_inches=bounds.padded(.04), transparent=True)
        paths.append(path)
    plt.close(fig)
    return paths


def plot_maps(frame: pd.DataFrame, out: Path) -> list[Path]:
    plt.rcParams.update({"font.family": "DejaVu Sans", "svg.fonttype": "none", "font.size": 11})
    padding = .025 * max(np.ptp(frame.x), np.ptp(frame.y))
    limits = (frame.x.min() - padding, frame.x.max() + padding,
              frame.y.min() - padding, frame.y.max() + padding)
    outputs = []
    for _, stem, focus, title, _ in FIGURES:
        labels = list(CLASSES) if focus is None else [focus]
        handles = [Patch(facecolor=COLORS[label], label=f"{label}\n{members(label)}") for label in labels]
        if focus is not None:
            handles.append(Patch(facecolor=BACKGROUND, label="Other tissue bins"))
        fig, axes = plt.subplots(1, 3, figsize=(12.6, 5.4))
        for ax, day in zip(axes, DAYS):
            draw_panel(ax, frame[frame.day.eq(day)], focus, limits)
        fig.suptitle(title, fontsize=17, weight="bold", y=.98)
        fig.legend(handles=handles, loc="lower center", ncol=len(handles),
                   frameon=False, fontsize=10, bbox_to_anchor=(.5, .005))
        fig.subplots_adjust(left=.01, right=.99, top=.85, bottom=.13, wspace=.06)
        outputs.extend(save_figure(fig, out, stem))
        for day in DAYS:
            fig, ax = plt.subplots(figsize=(4.6, 5.9))
            draw_panel(ax, frame[frame.day.eq(day)], focus, limits)
            fig.suptitle(title, fontsize=13, weight="bold", y=.98)
            fig.legend(handles=handles, loc="lower center", ncol=1, frameon=False,
                       fontsize=9, bbox_to_anchor=(.5, .005))
            fig.subplots_adjust(left=.02, right=.98, top=.87, bottom=.24 if focus is None else .18)
            single = f"immune_regions/rep1/{stem.removeprefix('01_').removesuffix('_rep1')}_Day{day}"
            outputs.extend(save_figure(fig, out, single))
    return outputs


def validate(out: Path, frame: pd.DataFrame, counts: pd.DataFrame, outputs: list[Path]) -> dict:
    saved = pd.read_csv(out / "tables/immune_region_spatial_rep1.csv", dtype={"bin100": str},
                        float_precision="round_trip")
    assert saved.replicate.eq("rep1").all()
    assert set(saved["sample"]) == {f"Day{day}_rep1" for day in DAYS}
    assert not saved.duplicated(["sample", "bin100"]).any()
    for day in DAYS:
        raw = pd.read_csv(out / f"tables/spatial_Day{day}_rep1.csv", dtype={"bin100": str},
                          float_precision="round_trip").set_index("bin100")
        actual = saved[saved.day.eq(day)].set_index("bin100").reindex(raw.index)
        assert len(actual) == len(raw)
        np.testing.assert_allclose(actual[["x", "y", "niche_id"]], raw[["x", "y", "niche_id"]], rtol=0, atol=0)
        assert counts.loc[counts.day.eq(day), "n_parent_bins"].sum() == len(raw)
        assert np.isclose(counts.loc[counts.day.eq(day), "parent_fraction"].sum(), 1)
    for label, ids in CLASSES.items():
        assert saved.niche_id.isin(ids).equals(saved.paper_functional_class.eq(label))
    pngs = [path for path in outputs if path.suffix == ".png"]
    svgs = [path for path in outputs if path.suffix == ".svg"]
    assert len(pngs) == len(svgs) == 12
    for path in pngs:
        with Image.open(path) as img:
            img.verify()
    for path in svgs:
        content = path.read_text()
        assert "rep2" not in content and "<image" not in content, path
    return {"status": "passed", "replicate": "rep1", "all_source_parents_retained": True,
            "coordinate_and_niche_identity_verified": True, "classes_exhaustive_and_disjoint": True,
            "n_parent_bins": len(frame), "n_parent_bins_by_day": frame.groupby("day").size().to_dict(),
            "n_png": len(pngs), "n_vector_svg": len(svgs)}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", default=RUN)
    parser.add_argument("--legend-only", action="store_true", help="Export only the combined-region legend")
    args = parser.parse_args()
    out = results_dir("05-spac-seq", args.run, create=False)
    if args.legend_only:
        for path in plot_standalone_legend(out):
            print(path)
        return
    frame, annotations, inputs = load_frames(out)
    counts = frame.groupby(["sample", "day", "replicate", "paper_functional_class"], sort=False).size().rename("n_parent_bins").reset_index()
    counts["total_parent_bins"] = counts["sample"].map(frame.groupby("sample").size())
    counts["parent_fraction"] = counts.n_parent_bins / counts.total_parent_bins
    outputs = []
    for data, name in [(frame, "immune_region_spatial_rep1"),
                       (counts, "immune_region_coverage_rep1"), (annotations, "immune_region_mapping")]:
        path = out / f"tables/{name}.csv"
        data.to_csv(path, index=False)
        outputs.append(path)
    outputs += plot_maps(frame, out)
    checks = validate(out, frame, counts, outputs)
    def record(path: Path) -> dict:
        return {"path": str(path.resolve().relative_to(repo_root().resolve())), "sha256": sha(path)}
    manifest = {"created_utc": datetime.now(timezone.utc).isoformat(), "run": args.run,
                "supplement": "20261203b", "script": record(Path(__file__)),
                "inputs": [record(path) for path in inputs], "outputs": [record(path) for path in outputs],
                "annotation_source": "Inherited SPAC-seq Fig. 3E / Fig. S4B functional classes",
                "orientation": "Original x/y, y increasing upwards, matching 01_niche_atlas_rep1; no registration",
                "validation": checks}
    (out / "immune_regions_rep1_manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps(checks, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
