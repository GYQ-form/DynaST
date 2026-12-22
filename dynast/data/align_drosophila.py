"""Cross-period rigid+mirror registration for the drosophila 4D dataset.

Why this exists (design §1.4): the five drosophila periods are each internally
3D-aligned (slices stacked), but their coordinate FRAMES are not comparable
across periods — the A-P long axis lands on different axes, anterior/posterior
polarity flips, the xy scale differs ~7x, and z is not centered. Feeding those
raw coordinates to the coordinate-flow ODE would make it learn frame
rotation/flip/scale as if it were biological motion, poisoning the one
structure-free advantage we are betting on (geometric extrapolation).

This module estimates ONE similarity transform per period (isotropic scale +
2D rotation + optional mirror + z-centering) using anatomical LANDMARKS, not
expression, so it is robust to developmental deformation and fully
interpretable. It deliberately does NOT do per-cell non-rigid warping: removing
real tissue rearrangement is exactly what the ODE must learn (design §7).

Convention after alignment (a single common frame for all periods):
  * long (A-P) axis -> x; anterior (foregut/salivary gland) at x<0, posterior
    (hindgut) at x>0.
  * CNS (ventral) at y<0.
  * z centered at 0 and scaled by the SAME isotropic factor as xy (slice
    stacking stays proportional to in-plane spacing).
  * xy radius of gyration normalized to 1 (kills the ~7x unit/resolution gap;
    shape/aspect — e.g. the elongated L3 larva — is preserved).

Outputs (under ``data/real/drosophila/aligned/``):
  * ``<period>.npz``  : aligned spatial [N,3] + the transform params (cells in
    the SAME order as the raw h5ad, so the loader can index-match by position).
  * ``manifest.json`` : per-period transform + post-alignment landmark check
    (the §1.4 validation table) with a pass/fail flag.
  * ``<period>.h5ad`` : one self-contained, compressed AnnData per period
    (expression + domain + both coord frames in ``obsm['spatial']`` /
    ``obsm['spatial_raw']``) for the 3D viewer; needs the ``processed/`` cache.
"""
from __future__ import annotations

import argparse
import json

import h5py
import numpy as np

from ..utils import data_dir

# raw filename per developmental period (order = developmental time order)
PERIOD_FILES = {
    "E14-16h": "E14-16h_a_count_normal_stereoseq.h5ad",
    "E16-18h": "E16-18h_a_count_normal_stereoseq.h5ad",
    "L1": "L1_a_count_normal_stereoseq.h5ad",
    "L2": "L2_a_count_normal_stereoseq.h5ad",
    "L3": "L3_b_count_normal_stereoseq.h5ad",
}

# approximate hours after egg-laying at 25C (unequal time axis). These are
# representative midpoints; only the ORDER and rough spacing matter for the
# unequal-time ODE / linear-baseline interpolation, not exact values.
PERIOD_TIME = {
    "E14-16h": 15.0, "E16-18h": 17.0, "L1": 36.0, "L2": 60.0, "L3": 96.0,
}

# anatomical landmarks used for polarity pinning (design §2.1 step 3)
ANTERIOR = ("foregut", "salivary gland")   # -> x < 0
POSTERIOR = ("hindgut",)                    # -> x > 0
VENTRAL = ("CNS",)                          # -> y < 0


def _raw_dir():
    return data_dir("real", "drosophila", "raw", create=False)


def _aligned_dir():
    return data_dir("real", "drosophila", "aligned", create=True)


def _read_categorical(h, key):
    """Read an obs categorical column -> (codes [N] int, categories [list])."""
    grp = h[f"obs/{key}"]
    if isinstance(grp, h5py.Group):
        codes = grp["codes"][:]
        cats = [c.decode() if isinstance(c, bytes) else c
                for c in grp["categories"][:]]
    else:
        codes = grp[:]
        ref = grp.attrs.get("categories", None)
        cats = ([c.decode() if isinstance(c, bytes) else c for c in h[ref][:]]
                if ref is not None else None)
    return np.asarray(codes), cats


def _landmark_centroid(coords, codes, cats, names):
    """Mean xy(z) of all cells whose annotation is in ``names``. None if absent."""
    if cats is None:
        return None
    idx = [cats.index(n) for n in names if n in cats]
    if not idx:
        return None
    m = np.isin(codes, idx)
    if not m.any():
        return None
    return coords[m].mean(0)


def estimate_transform(coords, codes, cats):
    """Estimate the per-period similarity transform from landmarks.

    coords [N,3] raw spatial; codes/cats the annotation categorical.
    Returns (params dict, coords_aligned [N,3]). Steps mirror design §2.1:
      1. center xy at the cell-cloud mean; center z at its median.
      2. xy scale = 1 / radius-of-gyration (isotropic; kills the ~7x gap).
      3. rotate so the PCA long axis -> x.
      4. pin polarity with landmarks: anterior at x<0, posterior at x>0,
         CNS at y<0 (mirror an axis if a landmark says it is flipped).
    """
    xy = coords[:, :2].astype(np.float64)
    z = coords[:, 2].astype(np.float64)

    # 1. center
    xy_mean = xy.mean(0)
    z_med = np.median(z)
    xyc = xy - xy_mean
    zc = z - z_med

    # 2. isotropic xy scale: radius of gyration -> 1
    rg = np.sqrt((xyc ** 2).sum(1).mean()) + 1e-8
    s = 1.0 / rg
    xys = xyc * s
    # z shares the SAME isotropic scale so the xy:z ratio is preserved. The raw
    # slice spacing (~0.7) and in-plane NN spacing (~1.0) are the same physical
    # unit; scaling xy by ~13x while leaving z untouched would stretch the
    # z (slice-stacking) axis ~13x relative to xy -- both visually (thin slices
    # floating far apart) and, worse, in the coordinate-flow ODE's distance
    # metric. Scaling z by the same factor keeps the stack proportional.
    zc = zc * s

    # 3. PCA long axis -> x  (rotate by -angle of PC1)
    _, _, vt = np.linalg.svd(xys, full_matrices=False)
    pc1 = vt[0]
    ang = np.arctan2(pc1[1], pc1[0])         # angle of long axis vs +x
    ca, sa = np.cos(-ang), np.sin(-ang)
    R = np.array([[ca, -sa], [sa, ca]])
    xyr = xys @ R.T                          # long axis now ~ +x

    # 4. polarity pinning with landmarks (operate on the rotated frame)
    codes_arr = codes
    def lm(names):
        c = _landmark_centroid(np.column_stack([xyr, zc]), codes_arr, cats, names)
        return c

    flip_x = False
    flip_y = False
    ant = lm(ANTERIOR)
    post = lm(POSTERIOR)
    # decide x polarity: prefer anterior(<0); fall back to posterior(>0)
    if ant is not None:
        if ant[0] > 0:
            flip_x = True
    elif post is not None:
        if post[0] < 0:
            flip_x = True
    # if both present, sanity: anterior should end up left of posterior
    # (handled by the flip above; anterior drives it)

    ven = lm(VENTRAL)
    if ven is not None and ven[1] > 0:
        flip_y = True

    sx = -1.0 if flip_x else 1.0
    sy = -1.0 if flip_y else 1.0
    xyf = xyr * np.array([sx, sy])

    coords_aligned = np.column_stack([xyf, zc]).astype(np.float32)
    params = dict(xy_mean=xy_mean.tolist(), z_median=float(z_med),
                  scale=float(s), rot_angle=float(-ang),
                  flip_x=bool(flip_x), flip_y=bool(flip_y))
    return params, coords_aligned


def _landmark_table(coords, codes, cats):
    """Post-alignment §1.4 check: long-axis projection of each landmark + extent."""
    xy = coords[:, :2]
    tbl = {}
    for lm_name in ["foregut", "salivary gland", "hindgut", "CNS", "midgut"]:
        c = _landmark_centroid(coords, codes, cats, [lm_name])
        tbl[lm_name] = None if c is None else dict(
            x=round(float(c[0]), 3), y=round(float(c[1]), 3),
            z=round(float(c[2]), 3))
    tbl["_extent_xy"] = [round(float(np.ptp(xy[:, 0])), 3),
                         round(float(np.ptp(xy[:, 1])), 3)]
    tbl["_z_center"] = round(float(coords[:, 2].mean()), 3)
    return tbl


def _validate(period, tbl):
    """Pass if anterior at x<0, posterior at x>0, CNS at y<0 (when present)."""
    issues = []
    ant = tbl.get("foregut") or tbl.get("salivary gland")
    if ant is not None and ant["x"] >= 0:
        issues.append("anterior not at x<0")
    post = tbl.get("hindgut")
    if post is not None and post["x"] <= 0:
        issues.append("posterior(hindgut) not at x>0")
    cns = tbl.get("CNS")
    if cns is not None and cns["y"] >= 0:
        issues.append("CNS not at y<0")
    return len(issues) == 0, issues


def align_all(periods=None, verbose=True):
    """Register every period and cache aligned coords + manifest.

    Reads only ``obsm/spatial`` + ``obs/annotation`` from each h5ad (never the
    GB-scale expression matrix), so this is cheap. Returns the manifest dict.
    """
    periods = periods or list(PERIOD_FILES)
    raw = _raw_dir()
    out_dir = _aligned_dir()
    manifest = {"convention": "long-axis->x (anterior x<0, posterior x>0), "
                              "CNS y<0, z centered + scaled by same isotropic "
                              "factor as xy, xy radius-of-gyration=1",
                "periods": {}}
    all_pass = True
    for p in periods:
        fp = raw / PERIOD_FILES[p]
        with h5py.File(fp, "r") as h:
            coords = h["obsm/spatial"][:].astype(np.float64)
            codes, cats = _read_categorical(h, "annotation")
        params, aligned = estimate_transform(coords, codes, cats)
        tbl = _landmark_table(aligned, codes, cats)
        ok, issues = _validate(p, tbl)
        all_pass = all_pass and ok
        np.savez_compressed(out_dir / f"{p}.npz", spatial=aligned,
                            spatial_raw=coords.astype(np.float32),
                            **{f"param_{k}": np.asarray(v) for k, v in params.items()})
        manifest["periods"][p] = dict(
            time=PERIOD_TIME[p], n_cells=int(coords.shape[0]),
            transform=params, landmark_check=tbl, pass_=ok, issues=issues)
        if verbose:
            flag = "OK " if ok else "FAIL"
            print(f"[{flag}] {p:8s} scale={params['scale']:.4f} "
                  f"rot={np.degrees(params['rot_angle']):6.1f}deg "
                  f"flip=({int(params['flip_x'])},{int(params['flip_y'])}) "
                  f"-> {issues if issues else 'landmarks consistent'}")
    manifest["all_pass"] = bool(all_pass)
    with open(out_dir / "manifest.json", "w") as f:
        json.dump(manifest, f, indent=2)
    if verbose:
        print(f"\nmanifest -> {out_dir / 'manifest.json'}  all_pass={all_pass}")

    # Persist one self-contained, compressed h5ad per period for the viewer.
    # Needs the processed/ expression cache; best-effort (skip with a warning if
    # a period hasn't been processed yet).
    try:
        from dynast.data.h5ad_io import save_aligned_h5ad
        for p in periods:
            try:
                path = save_aligned_h5ad(p)
                if verbose:
                    print(f"h5ad   {p:8s} -> {path}")
            except FileNotFoundError as e:
                print(f"[warn] h5ad for {p} skipped (missing cache): {e}")
    except Exception as e:  # never fail alignment over a viewer-only artifact
        print(f"[warn] aligned h5ad export skipped: {e}")
    return manifest


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--periods", default=None,
                    help="comma-separated subset (default: all five)")
    args = ap.parse_args()
    periods = ([s.strip() for s in args.periods.split(",")]
               if args.periods else None)
    align_all(periods=periods)


if __name__ == "__main__":
    main()


