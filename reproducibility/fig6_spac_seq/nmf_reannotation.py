#!/usr/bin/env python3
"""Reannotate the six original SPAC NMF components and audit their dynamics."""
from __future__ import annotations

import argparse
import hashlib
import json
import platform
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
import numpy as np
import pandas as pd
from scipy import stats

from dynast.data.spac_seq import load_section, SAMPLES
from dynast.contrib.spac_seq import niche_label
from dynast.contrib.spac_seq import threshold_activation_intervals
from dynast.utils import data_dir, results_dir

RUN = "20261123a-spac-nmf-biological-reannotation"
OUT = results_dir("05-spac-seq", RUN)
BASE = results_dir("05-spac-seq", create=False)
OLD = BASE / "20260819a-spac-nmf-weighted-reanalysis"
FOLLOW = BASE / "20260911a-spac-figure4-followup"
LATER = BASE / "20261116c-spac-pathway-six-gp-dynamics"
NMF = BASE / "20260806a-spac-seq-dynast-biology/programs/program_loadings.csv"
META = BASE / "20260816b-dynast-four-story-reanalysis/checkpoints/cell_niche/meta.json"
NTC = "sgnon-targeting"
RECOVERED = {"sgCd44", "sgKcna3", "sgPomt1", "sgSlc39a8"}
IDS = [f"GP{i}" for i in range(1, 7)]
NAMES = {
    "GP1": "MHC antigen processing / myeloid phagolysosome",
    "GP2": "Muscle-associated contractile / cytoskeletal",
    "GP3": "Tumor-associated migration / tissue remodeling",
    "GP4": "Sarcomere / skeletal-muscle contractile",
    "GP5": "Mitochondrial respiration / contractile stress",
    "GP6": "Inflammation-associated EMT",
}
COLORS = dict(zip(IDS, ["#2378B5", "#CDA349", "#AE4388", "#738F42", "#CC7766", "#805AA4"]))
FOCAL = ["GP1", "GP3", "GP6"]
NICHE_ZH = [" ", " ", " ", " ",
            "", "", "", "",
            "", "", "", ""]
NICHE_CLASSES = {
    "Immune activation": {1, 3, 10},
    "Immune suppression": {0, 6, 7, 11},
    "Fibrosis": {2, 4, 5, 8, 9},
}
INPUTS: set[Path] = set()


def read(path: Path, **kwargs) -> pd.DataFrame:
    INPUTS.add(path)
    return pd.read_csv(path, **kwargs)


def save(df: pd.DataFrame, name: str) -> None:
    (OUT / "tables").mkdir(exist_ok=True)
    df.to_csv(OUT / "tables" / f"{name}.csv", index=False)


def sha(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def figure(fig, name: str) -> None:
    (OUT / "figures" / name).parent.mkdir(parents=True, exist_ok=True)
    for extension in ("png", "svg"):
        fig.savefig(OUT / "figures" / f"{name}.{extension}", dpi=180, bbox_inches="tight")
    plt.close(fig)


def inputs():
    load = read(NMF)
    load["gp"] = "GP" + (load.component.astype(int) + 1).astype(str)
    assert not load.duplicated(["gp", "gene"]).any()
    assert load.groupby("gp").size().eq(4185).all()
    meta = json.loads(META.read_text())["meta"]
    INPUTS.add(META)
    mapping = {i: int(s.split("_")[-1]) for i, s in enumerate(meta["domain_names"])}
    labelmap = load[["paper_label", "gp"]].drop_duplicates().set_index("paper_label").gp.to_dict()
    names = load[["gp", "component", "paper_label"]].drop_duplicates().sort_values("gp")
    names["new_name"] = names.gp.map(NAMES)
    save(names, "program_names")
    return load, meta["genes"], mapping, labelmap


def libraries():
    base = BASE / "20261116b-spac-pathway-six-gp-pilot/inputs/gene_sets"
    files = {"GO_BP": "m5.go.bp.v2025.1.Mm.symbols.gmt",
             "REACTOME": "m2.cp.reactome.v2025.1.Mm.symbols.gmt",
             "HALLMARK": "mh.all.v2025.1.Mm.symbols.gmt"}
    result = {}
    for source, name in files.items():
        path = base / name
        INPUTS.add(path)
        result[source] = {x[0]: set(x[2:]) for line in path.read_text().splitlines()
                          if len(x := line.split("\t")) > 2}
    return result


def enrichment(load, panel, run_gsea=False):
    libs = libraries()
    universe = set(load.gene)
    qc = read(BASE / "20260916b-spac-nmf-expression-qc/loading_expression_audit.csv")
    detected = set(qc.loc[qc.sampled_detection_frac.ge(.01), "gene"])
    rows = []
    scenarios = [("top50", 50, universe), ("top100", 100, universe),
                 ("top200", 200, universe), ("top100_detected1pct", 100, universe & detected),
                 ("top100_panel", 100, universe & set(panel))]
    for scenario, top, background in scenarios:
        for gp, g in load.groupby("gp"):
            query = set(g.loc[g["rank"].le(top), "gene"]) & background
            for source, sets in libs.items():
                for term, original in sets.items():
                    termgenes = original & background
                    k = len(termgenes)
                    if not 10 <= k <= 1000:
                        continue
                    overlap = query & termgenes
                    p = stats.hypergeom.sf(len(overlap)-1, len(background), k, len(query))
                    rows.append({"scenario": scenario, "gp": gp, "source": source, "term": term,
                                 "background_size": len(background), "query_size": len(query),
                                 "term_size": k, "overlap": len(overlap), "p_value": p,
                                 "fold_enrichment": len(overlap)/len(query)/(k/len(background)),
                                 "genes": ";".join(sorted(overlap))})
    ora = pd.DataFrame(rows)
    ora["q_global"] = ora.groupby("scenario").p_value.transform(stats.false_discovery_control)
    ora["q_per_gp"] = ora.groupby(["scenario", "gp"]).p_value.transform(stats.false_discovery_control)
    save(ora, "ora_all")
    sig = ora[ora.q_global.le(.05)]
    save(sig, "ora_significant")
    save(sig.groupby(["scenario", "gp", "source"]).size().rename("n_significant").reset_index(), "ora_summary")
    save(ora[ora.scenario.eq("top100")].sort_values("q_global").groupby("gp").head(12), "ora_top_terms")
    cov = []
    for gp,g in load.groupby("gp"):
        inside = g[g.gene.isin(panel)]
        cov.append({"gp": gp, "n_full": len(g), "n_panel": len(inside),
                    "full_loading_mass_in_panel": inside.loading.sum()/g.loading.sum(),
                    "top100_gene_panel_count": int((inside["rank"]<=100).sum()),
                    "top100_loading_mass": g.loc[g["rank"]<=100, "loading"].sum()/g.loading.sum(),
                    "effective_gene_number_panel": inside.loading.sum()**2 / (inside.loading**2).sum()})
    save(pd.DataFrame(cov), "loading_panel_coverage")
    overlaps = []
    for p in IDS:
        for q in IDS:
            a = set(load.loc[load.gp.eq(p) & load["rank"].le(100), "gene"])
            b = set(load.loc[load.gp.eq(q) & load["rank"].le(100), "gene"])
            overlaps.append({"gp1":p,"gp2":q,"intersection":len(a&b),"jaccard":len(a&b)/len(a|b)})
    save(pd.DataFrame(overlaps), "top100_overlap")
    if run_gsea:
        import gseapy
        result = []
        for gp,group in load.groupby("gp"):
            for source in ("HALLMARK", "REACTOME"):
                print("GSEA", gp, source, flush=True)
                res = gseapy.prerank(group[["gene", "loading"]], gene_sets={t:sorted(g) for t,g in libs[source].items()},
                                    min_size=10, max_size=1000, permutation_num=5000,
                                    weight=1, seed=20261123, threads=6, outdir=None, no_plot=True).res2d
                res["gp"] = gp
                res["source"] = source
                result.append(res)
        gsea = pd.concat(result, ignore_index=True)
        save(gsea, "native_mouse_gsea")
    return ora


def weighted_scores(counts, genes, load, panel):
    """Calculate scores with explicit denominator and gene-set scope."""
    gene_index = {g:i for i,g in enumerate(genes)}
    universe = sorted(set(load.gene) & set(gene_index))
    weights = load.pivot(index="gene", columns="gp", values="loading").reindex(index=universe, columns=IDS).to_numpy()
    panel_mask = np.asarray([g in set(panel) for g in universe])
    rank = load.pivot(index="gene", columns="gp", values="rank").reindex(index=universe, columns=IDS).to_numpy()
    library = np.asarray(counts.sum(axis=1)).ravel()
    panel_library = np.asarray(counts[:, [gene_index[g] for g in panel]].sum(axis=1)).ravel()
    index = [gene_index[g] for g in universe]
    result = {}
    for denominator, totals in [("whole",library),("panel",panel_library)]:
        x = counts[:,index].astype(float).multiply((1e4/np.maximum(totals,1))[:,None]).tocsr()
        x.data = np.log1p(x.data)
        for mode, w in [("full",weights), ("panel",weights*panel_mask[:,None]),
                        ("top100",weights*(rank<=100))]:
            if denominator == "panel" and mode != "panel":
                continue
            result[f"{mode}_{denominator}"] = np.asarray(x @ (w/w.sum(axis=0)))
    return result, library


def observed(load, panel):
    cache = OUT / "tables/observed_niche.csv"
    if cache.exists():
        print("Using completed observed tables", flush=True)
        return
    rows, cellrows, overall, qcs, coherence = [], [], [], [], []
    for sample in SAMPLES:
        print("Observed", sample, flush=True)
        section = load_section(data_dir("real", "SPAC_seq_tumor", "raw", create=False), sample, with_guides=False)
        scores, library = weighted_scores(section.counts, section.genes, load, panel)
        qcs.append({"sample":sample,"n_bins":section.n_bins,"median_UMI":np.median(library),
                    "mean_UMI":library.mean(),"n_unassigned_niche":int((section.niche<0).sum())})
        for scope, values in scores.items():
            for j,gp in enumerate(IDS):
                overall.append({"sample":sample,"replicate":section.replicate,"day":section.day,"gp":gp,
                                "scope":scope,"mean":values[:,j].mean(),"n_bins":len(values)})
            for niche in range(12):
                mask = section.niche==niche
                if not mask.any():
                    continue
                for j,gp in enumerate(IDS):
                    rows.append({"sample":sample,"replicate":section.replicate,"day":section.day,"niche_id":niche,
                                 "gp":gp,"scope":scope,"mean":values[mask,j].mean(),"n_bins":int(mask.sum())})
                for cell in np.unique(section.cell_type[mask]):
                    cmask = mask & (section.cell_type==cell)
                    for j,gp in enumerate(IDS):
                        cellrows.append({"sample":sample,"replicate":section.replicate,"day":section.day,
                                         "niche_id":niche,"cell_type":str(cell),"gp":gp,"scope":scope,
                                         "mean":values[cmask,j].mean(),"n_bins":int(cmask.sum()),
                                         "proportion":cmask.sum()/mask.sum()})
        # Correlations are descriptive; bins are not animal replicates.
        for gp_index,gp in enumerate(IDS):
            coherence.append({"sample":sample,"gp":gp,
                              "full_vs_panel_r":np.corrcoef(scores["full_whole"][:,gp_index],scores["panel_whole"][:,gp_index])[0,1],
                              "top100_vs_full_r":np.corrcoef(scores["top100_whole"][:,gp_index],scores["full_whole"][:,gp_index])[0,1],
                              "score_vs_logdepth_r":np.corrcoef(scores["panel_whole"][:,gp_index],np.log1p(library))[0,1]})
        # Preserve one score per 100um parent for spatial display, not counts aggregation.
        spatial = pd.DataFrame(scores["panel_whole"], columns=IDS)
        spatial["x"], spatial["y"] = section.coords.T
        spatial["bin100"] = section.meta["bin100_id"]
        spatial["niche_id"] = section.niche
        spatial = spatial.groupby("bin100",sort=False).mean().reset_index()
        save(spatial, f"spatial_{sample}")
        del section, scores
    save(pd.DataFrame(rows), "observed_niche")
    save(pd.DataFrame(cellrows), "observed_celltype")
    save(pd.DataFrame(overall), "observed_overall")
    save(pd.DataFrame(qcs), "observed_qc")
    save(pd.DataFrame(coherence), "score_robustness")


def composition():
    cells = read(OUT / "tables/observed_celltype.csv")
    records, standards = [], []
    for (rep,niche,gp,scope),g in cells.groupby(["replicate","niche_id","gp","scope"]):
        means = g.pivot(index="cell_type",columns="day",values="mean").reindex(columns=[4,7,10])
        props = g.pivot(index="cell_type",columns="day",values="proportion").reindex(columns=[4,7,10]).fillna(0)
        # Standardize to common-support cell types with equal-day average weights.
        common = means.notna().all(axis=1)
        fixed = props.loc[common].mean(axis=1)
        fixed = fixed / fixed.sum()
        for day in (4,7,10):
            standards.append({"replicate":rep,"niche_id":niche,"gp":gp,"scope":scope,"day":day,
                              "standardized_mean":float(means.loc[common,day]@fixed),
                              "common_celltypes":int(common.sum()),"common_mass":float(props.loc[common,day].sum())})
        for a,b in [(4,7),(7,10),(4,10)]:
            # Missing type means have zero mass. A zero value completes the algebra,
            # with absent types separately flagged for interpretation.
            ma,mb=means[a].fillna(0),means[b].fillna(0)
            pa,pb=props[a],props[b]
            delta = float(pb@mb-pa@ma)
            comp = float((pb-pa)@((ma+mb)/2))
            within = float(((pa+pb)/2)@(mb-ma))
            assert np.isclose(delta,comp+within,atol=1e-10)
            records.append({"replicate":rep,"niche_id":niche,"gp":gp,"scope":scope,"from_day":a,"to_day":b,
                            "delta":delta,"composition_component":comp,"within_label_component":within,
                            "composition_abs_share":abs(comp)/(abs(comp)+abs(within)+1e-15),
                            "has_absent_celltype":bool(means[[a,b]].isna().any().any())})
    save(pd.DataFrame(records), "composition_decomposition")
    save(pd.DataFrame(standards), "composition_standardized")


def covariate_checks(load, panel):
    """Direct standardization and observed guide contrasts on the original bins."""
    from dynast.data.spac_tumor import _dominant_guides
    strata_rows, correlation_rows, guide_rows, type_rows = [], [], [], []
    rng = np.random.default_rng(20261123)
    depth_edges = np.asarray([0,16,32,64,128,256,512,1024,np.inf])
    for sample in SAMPLES:
        print("Covariates", sample, flush=True)
        section = load_section(data_dir("real","SPAC_seq_tumor","raw",create=False), sample,
                               with_guides=sample.endswith("rep1"))
        scores,library=weighted_scores(section.counts,section.genes,load,panel)
        values=scores["panel_whole"]
        frame=pd.DataFrame(values,columns=IDS)
        frame["niche_id"]=section.niche
        frame["cell_type"]=section.cell_type
        frame["depth_bin"]=np.digitize(library,depth_edges,right=False)-1
        frame["logdepth"]=np.log1p(library)
        frame["parent"]=section.meta["bin100_id"]
        for keys,g in frame[frame.niche_id.ge(0)].groupby(["niche_id","cell_type","depth_bin"],observed=True):
            common={"sample":sample,"replicate":section.replicate,"day":section.day,
                    "niche_id":int(keys[0]),"cell_type":keys[1],"depth_bin":int(keys[2]),"n_bins":len(g)}
            strata_rows.extend({**common,"gp":gp,"mean":g[gp].mean()} for gp in IDS)
        for cell,g in frame.groupby("cell_type"):
            for gp in IDS:
                type_rows.append({"sample":sample,"cell_type":cell,"gp":gp,"mean":g[gp].mean(),"n_bins":len(g)})
        # Residual correlations account for depth ranks, cell labels and niche labels.
        subset=frame.iloc[np.sort(rng.choice(len(frame),min(100000,len(frame)),replace=False))].copy()
        depth_rank=stats.rankdata(subset.logdepth)/len(subset)
        design=np.column_stack([np.ones(len(subset)),depth_rank,depth_rank**2,depth_rank**3,
                               pd.get_dummies(subset.cell_type,drop_first=True,dtype=float),
                               pd.get_dummies(subset.niche_id,drop_first=True,dtype=float)])
        ranked=np.column_stack([stats.rankdata(subset[gp]) for gp in IDS])
        residual=ranked-design@np.linalg.lstsq(design,ranked,rcond=None)[0]
        plain=np.corrcoef(ranked.T)
        partial=np.corrcoef(residual.T)
        for i,p in enumerate(IDS):
            for j,q in enumerate(IDS):
                correlation_rows.append({"sample":sample,"gp1":p,"gp2":q,"spearman":plain[i,j],
                                         "residual_rank_correlation":partial[i,j],"n_sampled_bins":len(subset)})
        if section.replicate=="rep1":
            frame["guide"]=_dominant_guides(section)
            for (niche,guide),g in frame[(frame.niche_id>=0)&frame.guide.ne("")].groupby(["niche_id","guide"]):
                n=frame[(frame.niche_id==niche)&frame.guide.eq(NTC)]
                if n.empty or guide==NTC:
                    continue
                ga=g.groupby(["cell_type","depth_bin"])[IDS].agg(["mean","size"])
                na=n.groupby(["cell_type","depth_bin"])[IDS].agg(["mean","size"])
                common=ga.index.intersection(na.index)
                common=[k for k in common if ga.loc[k,("GP1","size")]>=5 and na.loc[k,("GP1","size")]>=5]
                if common:
                    ga,na=ga.loc[common],na.loc[common]
                    w=(ga[("GP1","size")]/ga[("GP1","size")].sum()+na[("GP1","size")]/na[("GP1","size")].sum())/2
                for gp in IDS:
                    guide_rows.append({"sample":sample,"day":section.day,"niche_id":int(niche),"guide":guide,"gp":gp,
                                       "raw_delta":g[gp].mean()-n[gp].mean(),
                                       "matched_delta":float((ga[(gp,"mean")]-na[(gp,"mean")])@w) if len(common) else np.nan,
                                       "n_common_strata":len(common),"guide_n_bins":len(g),"ntc_n_bins":len(n),
                                       "guide_n_parents":g.parent.nunique(),"ntc_n_parents":n.parent.nunique(),
                                       "guide_retained_fraction":ga[("GP1","size")].sum()/len(g) if common else 0,
                                       "ntc_retained_fraction":na[("GP1","size")].sum()/len(n) if common else 0})
        del section,scores,frame
    strata=pd.DataFrame(strata_rows)
    save(strata,"observed_depth_celltype_strata")
    save(pd.DataFrame(correlation_rows),"score_partial_correlations")
    save(pd.DataFrame(guide_rows),"observed_guide_matched_contrasts")
    save(pd.DataFrame(type_rows),"observed_celltype_overall")
    standardized=[]
    for (rep,niche,gp),g in strata.groupby(["replicate","niche_id","gp"]):
        for adjust in ("depth", "depth_celltype"):
            keys=["depth_bin"] if adjust=="depth" else ["depth_bin","cell_type"]
            temp=g.assign(total=g["mean"]*g.n_bins).groupby(["day",*keys]).agg(total=("total","sum"),n=("n_bins","sum")).reset_index()
            temp["mean"]=temp.total/temp.n
            ns=temp.pivot(index=keys,columns="day",values="n").reindex(columns=[4,7,10]).fillna(0)
            means=temp.pivot(index=keys,columns="day",values="mean").reindex(columns=[4,7,10])
            keep=ns.min(axis=1)>=30
            if not keep.any():
                continue
            weights=(ns.loc[keep]/ns.loc[keep].sum(axis=0)).mean(axis=1)
            weights=weights/weights.sum()
            for day in (4,7,10):
                standardized.append({"replicate":rep,"niche_id":niche,"gp":gp,"adjustment":adjust,"day":day,
                                     "mean":float(means.loc[keep,day]@weights),"n_common_strata":int(keep.sum()),
                                     "retained_fraction":ns.loc[keep,day].sum()/ns[day].sum()})
    save(pd.DataFrame(standardized),"depth_standardized_niche")


def interval_metrics(t,y,threshold):
    intervals = threshold_activation_intervals(t,y,threshold)
    return {"threshold":float(threshold),"duration":sum(b-a for a,b in intervals),
            "onset":intervals[0][0] if intervals else np.nan,
            "offset":intervals[-1][1] if intervals else np.nan,
            "segments":len(intervals),"left_censored":bool(y[0]>=threshold),
            "right_censored":bool(y[-1]>=threshold),"intervals":json.dumps(intervals)}


def curve_metrics(t,y):
    relative = np.ptp(y)/max(np.mean(np.abs(y)),1e-12)
    normalized = (y-y.min())/max(np.ptp(y),1e-15)
    auc = float(np.trapezoid(y,t))
    shape_auc = float(np.trapezoid(normalized,t))
    idx = int(np.argmax(y))
    result = {"peak_day":float(t[idx]),"peak_boundary":idx in (0,len(t)-1),"score_mean":float(y.mean()),
              "relative_range":relative,"identifiable":relative>=1e-4,"auc":auc,
              "shape_centroid":float(np.trapezoid(t*normalized,t)/shape_auc) if shape_auc>1e-10 else np.nan}
    threshold=y.min()+.5*np.ptp(y)
    result.update({f"amp50_{k}":v for k,v in interval_metrics(t,y,threshold).items()})
    return result


def dynamics(mapping,labelmap):
    raw = read(OUT / "tables/observed_niche.csv")
    records, curves = [], []
    for mode in ("cell","domain"):
        d=read(OLD / f"dense/{mode}_niche/dense_domain_program_scores.csv")
        d["gp"]=d.program.map(labelmap)
        d["niche_id"]=d.domain.map(mapping)
        d["day"]=(4+6*d.time).round(8)
        d["state_mode"]=mode
        curves.append(d)
        for (gp,niche),g in d.groupby(["gp","niche_id"]):
            g=g.sort_values("day")
            t,y=g.day.to_numpy(),g.score.to_numpy()
            metrics=curve_metrics(t,y)
            a=raw[(raw.gp==gp)&(raw.niche_id==niche)&(raw.replicate=="rep1")&(raw.scope=="panel_panel")].sort_values("day")
            pred=np.interp([4,7,10],t,y)
            obs=a["mean"].to_numpy()
            metrics["anchor_pearson_n3"]=float(np.corrcoef(pred,obs)[0,1])
            metrics["observed_peak_day"]=int(a.day.iloc[np.argmax(obs)])
            linear=np.interp(t,[4,7,10],obs)
            pn=(y-y.min())/max(np.ptp(y),1e-15)
            ln=(linear-linear.min())/max(np.ptp(linear),1e-15)
            metrics["shape_rmse_vs_linear"]=float(np.sqrt(np.mean((pn-ln)**2)))
            metrics["linear_peak_day"]=float(t[np.argmax(linear)])
            metrics["predicted_middle_excess"]=float((y.max()-max(y[0],y[-1]))/max(np.ptp(y),1e-15))
            records.append({"state_mode":mode,"gp":gp,"niche_id":int(niche),**metrics})
    save(pd.concat(curves), "dense_curves")
    save(pd.DataFrame(records), "dense_metrics")


def guide_metrics(mapping,labelmap):
    scores=read(FOLLOW/"tables/guide_scores_complete_panel_20260910a.csv")
    assert not scores.duplicated(["guide","domain","program","time"]).any()
    scores["niche_id"]=scores.domain.map(mapping)
    scores["gp"]=scores.program.map(labelmap)
    cov=read(LATER/"tables/guide_niche_coverage.csv")
    # The independent audit used the same checkpoint, seed, cap and guide stratification.
    # Check exact day totals before using its sampled niche-level coverage.
    original=read(OLD/"guide/full_panel/cell/guide_counts.csv")
    sampled=cov.groupby(["guide","day"]).n_sampled_20um_pseudoparticles.sum().unstack().reindex(original.guide).fillna(0)
    diffs=sampled[[4,7,10]].to_numpy()-original[["n_day4","n_day7","n_day10"]].to_numpy()
    audit=pd.DataFrame(diffs,columns=["day4_delta","day7_delta","day10_delta"])
    audit["guide"]=original.guide.to_numpy()
    save(audit,"coverage_totals_crosscheck")
    # Totals can differ by 1 when unassigned niches were removed in the newer loader.
    if np.max(np.abs(diffs))>1:
        raise ValueError("Sampled guide coverage disagrees with original input counts")
    cindex=cov[cov.niche_id.ge(0)].set_index(["guide","niche_id","day"])
    ntc=scores[scores.guide.eq(NTC)]
    rows=[]
    for (guide,gp,niche),g in scores[~scores.guide.eq(NTC)].groupby(["guide","gp","niche_id"]):
        g=g.sort_values("day")
        n=ntc[(ntc.gp==gp)&(ntc.niche_id==niche)].sort_values("day")
        t,y,z=g.day.to_numpy(),g.score.to_numpy(),n.score.to_numpy()
        assert len(t)==61 and np.allclose(t,n.day)
        gm,nm=curve_metrics(t,y),curve_metrics(t,z)
        row={"guide":guide,"gp":gp,"niche_id":int(niche),"recovered":guide in RECOVERED}
        row.update({"guide_"+k:v for k,v in gm.items()})
        row.update({"ntc_"+k:v for k,v in nm.items()})
        for metric in ("peak_day","shape_centroid","amp50_duration"):
            row["delta_"+metric]=gm[metric]-nm[metric]
        row["relative_auc_delta"]=gm["auc"]/nm["auc"]-1
        for who in ("guide","ntc"):
            for day in (4,7,10):
                key=(guide if who=="guide" else NTC,int(niche),day)
                v=cindex.loc[key] if key in cindex.index else None
                row[f"{who}_sampled_d{day}"]=int(v.n_sampled_20um_pseudoparticles) if v is not None else 0
                row[f"{who}_parents_d{day}"]=int(v.n_sampled_100um_parents) if v is not None else 0
                row[f"{who}_rawparents_d{day}"]=int(v.n_raw_100um_parent_bins) if v is not None else 0
        row["supported_all_days"]=all(row[f"{who}_sampled_d{d}"]>0 for who in ("guide","ntc") for d in (4,7,10))
        row["coverage30"]=all(row[f"{who}_sampled_d{d}"]>=30 for who in ("guide","ntc") for d in (4,7,10))
        row["parents10"]=all(row[f"{who}_parents_d{d}"]>=10 for who in ("guide","ntc") for d in (4,7,10))
        rows.append(row)
    events=pd.DataFrame(rows)
    save(events,"guide_events")
    save(scores,"guide_curves")


def summarize_guides(events):
    """Describe every computed event, without coverage or timing selection."""
    rows=[]
    for gp,g in events.groupby("gp"):
        # Round to the prediction grid to avoid classifying float noise as a shift.
        peak=g.delta_peak_day.round(1)
        row={"gp":gp,"n_events":len(g),"n_guides":g.guide.nunique(),
             "n_peak_earlier":int((peak<0).sum()),"n_peak_unchanged":int((peak==0).sum()),
             "n_peak_later":int((peak>0).sum())}
        for metric in ("delta_peak_day","delta_amp50_duration","relative_auc_delta"):
            for key,value in {"min":g[metric].min(),"median":g[metric].median(),
                              "max":g[metric].max()}.items():
                row[f"{metric}_{key}"]=float(value)
        rows.append(row)
    save(pd.DataFrame(rows),"guide_all_events_summary")
    all_keys=pd.MultiIndex.from_product([sorted(events.guide.unique()),range(12),IDS],
                                        names=["guide","niche_id","gp"])
    present=pd.MultiIndex.from_frame(events[["guide","niche_id","gp"]])
    save(all_keys.difference(present).to_frame(index=False),"guide_unavailable_combinations")


def niche_context_tables(metrics):
    """Keep inherited spatial annotations separate from NMF program definitions."""
    from dynast.contrib import spac_seq as spac_story_labels
    INPUTS.add(Path(spac_story_labels.__file__))
    INPUTS.add(BASE/"20260810b-spac-spatial-domain-control/NICHE_DOMAIN_FUNCTION_INTERPRETATION.md")
    annotations=pd.DataFrame([
        {"niche_id":n,"paper_niche":f"N{n+1}","niche_label":niche_label(n),
         "niche_name_zh":NICHE_ZH[n],
         "paper_functional_class":next(k for k,v in NICHE_CLASSES.items() if n in v),
         "annotation_source":"SPAC-seq Fig. 3E; Fig. S4B; Niche assignment Methods"}
        for n in range(12)
    ])
    save(annotations,"niche_annotations")
    columns=["niche_id","gp","peak_day","amp50_duration","amp50_onset","amp50_offset",
             "amp50_intervals","relative_range"]
    context=metrics[metrics.state_mode.eq("cell")][columns].merge(
        annotations,on="niche_id",validate="many_to_one")
    save(context,"niche_program_context")
    return annotations


def activation_plots(metrics):
    """Draw all six programs in each niche, including disjoint intervals."""
    import textwrap
    labels=[p+" "+textwrap.fill(NAMES[p],35,subsequent_indent="     ") for p in IDS]
    def panel(ax,niche):
        sub=metrics[metrics.niche_id.eq(niche)].set_index("gp")
        for i,p in enumerate(IDS):
            for start,end in json.loads(sub.loc[p,"amp50_intervals"]):
                ax.plot([start,end],[i,i],color=COLORS[p],lw=5,solid_capstyle="round")
                ax.scatter([start,end],[i,i],s=24,color=COLORS[p],edgecolor="white",lw=.6,zorder=3)
        ax.set(xlim=(4,10),ylim=(-.5,5.5),xticks=range(4,11),
               yticks=range(6),yticklabels=labels)
        ax.set_title(niche_label(niche),loc="left",fontsize=11)
        ax.tick_params(axis="y",labelsize=9)
        ax.set_axisbelow(True)
        ax.grid(axis="x",color="#e5e7eb")
    description="Half-amplitude threshold (within-curve scaled score >= 0.5)"
    fig,axes=plt.subplots(4,3,figsize=(20,16),sharex=True,sharey=True)
    for niche,ax in enumerate(axes.flat):
        panel(ax,niche)
    for ax in axes[-1,:]: ax.set_xlabel("Day",fontsize=12)
    fig.suptitle(f"Gene-program activation windows across niches\n{description}",
                 y=.995,fontsize=18,fontweight="bold")
    fig.subplots_adjust(left=.19,right=.99,top=.93,bottom=.045,wspace=.08,hspace=.18)
    figure(fig,"03_all_niches_activation_windows_amp50")
    for niche in range(12):
        fig,ax=plt.subplots(figsize=(10,5.8))
        panel(ax,niche)
        ax.set_xlabel("Day")
        fig.suptitle(description,fontsize=12)
        fig.tight_layout()
        figure(fig,f"activation_windows/amp50/niche_N{niche+1:02d}")


def manuscript_figure_index():
    """Tie manuscript citations to concrete panels and their source tables."""
    index=pd.DataFrame([
        ("Fig. 4a","01_enrichment_evidence","Top-100 pathway enrichment","ora_display_terms"),
        ("Fig. 4b","05_spatial_focal_rep1","Spatial GP1, GP3 and GP6 scores","spatial_Day4_rep1;spatial_Day7_rep1;spatial_Day10_rep1"),
        ("Fig. 4c","02_focal_niche_trajectories","Continuous focal program trajectories","dense_curves"),
        ("Fig. 4d","03_all_niches_activation_windows_amp50","Six-program half-amplitude activation windows by niche","dense_metrics"),
        ("Fig. 4e","07_guide_peak_shift","Focal program peak differences","guide_events"),
        ("Fig. 4f","07_guide_shape_duration","Focal program half-amplitude duration differences","guide_events"),
        ("Fig. 4g","08_guide_cases_normalized","Guide and NTC trajectories, independently scaled","representative_guide_cases;representative_guide_curves_normalized"),
        ("Supplementary Fig. 12","02_all_niche_trajectories","Continuous trajectories of all six programs","dense_curves"),
        ("Supplementary Fig. 13a","07_guide_peak_shift_all","Peak differences for all six programs","guide_events"),
        ("Supplementary Fig. 13b","07_guide_shape_duration_all","Half-amplitude duration differences for all six programs","guide_events"),
        ("Supplementary Fig. 14","07_guide_auc_all","Relative AUC differences","guide_events"),
        ("Supplementary Fig. 15","04_observed_covariate_sensitivity","Depth and cell-type standardization","depth_standardized_niche;observed_niche"),
        ("Supplementary Fig. 16a","05_spatial_programs_rep1","Spatial scores, replicate 1","spatial_Day4_rep1;spatial_Day7_rep1;spatial_Day10_rep1"),
        ("Supplementary Fig. 16b","05_spatial_programs_rep2","Spatial scores, replicate 2","spatial_Day4_rep2;spatial_Day7_rep2;spatial_Day10_rep2"),
        ("Supplementary Fig. 17","06_program_dependency","Top-100 overlap and program score correlations","top100_overlap;score_partial_correlations"),
    ],columns=["citation","figure_stem","description","source_tables"])
    for citation in ["Fig. 4c","Fig. 4d","Fig. 4e","Fig. 4f","Fig. 4g",
                     "Supplementary Fig. 12","Supplementary Fig. 13a","Supplementary Fig. 13b",
                     "Supplementary Fig. 14"]:
        index.loc[index.citation.eq(citation),"source_tables"]+=";niche_annotations"
    return index


def plots():
    from matplotlib.lines import Line2D
    import textwrap
    plt.rcParams.update({"font.size":9,"axes.spines.top":False,"axes.spines.right":False,
                         "svg.fonttype":"none","axes.titlesize":10})
    tables=OUT/"tables"
    dense=read(tables/"dense_curves.csv")
    metrics=read(tables/"dense_metrics.csv")
    annotations=niche_context_tables(metrics)
    cell=dense[dense.state_mode.eq("cell")]
    cm=metrics[metrics.state_mode.eq("cell")]
    raw=read(tables/"observed_niche.csv")
    standardized=read(tables/"depth_standardized_niche.csv")
    ora=read(tables/"ora_all.csv")
    events=read(tables/"guide_events.csv")
    guides=read(tables/"guide_curves.csv")
    summarize_guides(events)
    normalize=lambda y:(np.asarray(y)-np.min(y))/max(np.ptp(y),1e-12)

    selected=["GOBP_ANTIGEN_PROCESSING_AND_PRESENTATION_OF_PEPTIDE_ANTIGEN",
              "REACTOME_MHC_CLASS_II_ANTIGEN_PRESENTATION","REACTOME_INNATE_IMMUNE_SYSTEM",
              "REACTOME_ANTIGEN_PROCESSING_CROSS_PRESENTATION","REACTOME_ER_PHAGOSOME_PATHWAY",
              "REACTOME_EXTRACELLULAR_MATRIX_ORGANIZATION","REACTOME_DEGRADATION_OF_THE_EXTRACELLULAR_MATRIX",
              "GOBP_CELL_MOTILITY","HALLMARK_EPITHELIAL_MESENCHYMAL_TRANSITION",
              "HALLMARK_INTERFERON_GAMMA_RESPONSE","HALLMARK_INTERFERON_ALPHA_RESPONSE",
              "REACTOME_STRIATED_MUSCLE_CONTRACTION","GOBP_MYOFIBRIL_ASSEMBLY",
              "HALLMARK_MYOGENESIS","REACTOME_RESPIRATORY_ELECTRON_TRANSPORT",
              "GOBP_OXIDATIVE_PHOSPHORYLATION"]
    show=ora[ora.scenario.eq("top100") & ora.term.isin(selected)].copy()
    save(show,"ora_display_terms")
    fig,ax=plt.subplots(figsize=(11,7))
    for row in show.itertuples():
        if row.q_global>.05: continue
        ax.scatter(IDS.index(row.gp),selected.index(row.term),s=15+6*row.overlap,
                   c=[-np.log10(max(row.q_global,1e-40))],cmap="viridis",vmin=1.3,vmax=16,edgecolor="white",lw=.4)
    from matplotlib.cm import ScalarMappable
    fig.colorbar(ScalarMappable(norm=plt.Normalize(1.3,16),cmap="viridis"),ax=ax,label="-log10(BH q), capped at 16")
    ax.set(xticks=range(6),xticklabels=IDS,yticks=range(len(selected)),
           yticklabels=[textwrap.fill(x.replace("REACTOME_","").replace("GOBP_","").replace("HALLMARK_","").replace("_"," ").capitalize(),52) for x in selected],
           title="Gene-program enrichment: top-100 ORA, 4,185-gene background")
    ax.invert_yaxis();ax.set_xlim(-.6,5.6);ax.grid(axis="x",alpha=.15)
    fig.text(.01,-.03,"Dots: global BH q <= 0.05; area reflects overlapping genes. GO BP / Reactome / Hallmark, mouse 2025.1.Mm.",fontsize=9)
    figure(fig,"01_enrichment_evidence")

    for mode,programs in [("all",IDS),("focal",FOCAL)]:
        fig,axes=plt.subplots(3,4,figsize=(17,10),sharex=True,sharey=True)
        for niche,ax in enumerate(axes.flat):
            for gp in programs:
                d=cell[cell.niche_id.eq(niche)&cell.gp.eq(gp)].sort_values("day")
                ax.plot(d.day,normalize(d.score),color=COLORS[gp],lw=1.8,label=gp)
            ax.set(title=niche_label(niche),xticks=range(4,11),yticks=[0,.5,1],ylim=(-.03,1.03))
        handles=[Line2D([0],[0],color=COLORS[p],label=p+" "+NAMES[p]) for p in programs]
        fig.suptitle("Continuous gene-program trajectories across niches",fontsize=16,y=.995)
        fig.legend(handles=handles,loc="upper center",bbox_to_anchor=(.5,.965),ncol=2,fontsize=9,frameon=False)
        fig.supxlabel("Day");fig.supylabel("Within-curve 0-1 scaling")
        fig.text(.06,.01,"DynaST trajectories; each program-niche curve is independently min-max scaled over Day 4-10.",fontsize=9)
        fig.tight_layout(rect=(.02,.03,1,.9));figure(fig,f"02_{mode}_niche_trajectories")

    activation_plots(cm)

    fig,axes=plt.subplots(3,2,figsize=(12,10))
    for i,gp in enumerate(FOCAL):
        for j,rep in enumerate(["rep1","rep2"]):
            ax=axes[i,j]
            for scope,style,label in [("raw","--","Unadjusted"),("depth",":","Depth standardized"),("depth_celltype","-","Depth + cell-label standardized")]:
                if scope=="raw":
                    sub=raw[raw.gp.eq(gp)&raw.replicate.eq(rep)&raw.scope.eq("panel_whole")]
                else:
                    sub=standardized[standardized.gp.eq(gp)&standardized.replicate.eq(rep)&standardized.adjustment.eq(scope)]
                mean=sub.groupby("day")["mean"].mean()
                ax.plot(mean.index,mean,ls=style,marker="o",label=label,color={"raw":"#9BA3AE","depth":"#CBA74C","depth_celltype":COLORS[gp]}[scope])
                if scope=="depth_celltype":
                    for _,s in sub.groupby("niche_id"): ax.plot(s.day,s["mean"],color=COLORS[gp],alpha=.14,lw=.7)
            ax.set(title=f"{gp} | {rep}",xticks=[4,7,10],ylabel="Observed weighted log1p(CP10K)")
            ax.grid(alpha=.15)
    axes[0,0].legend(fontsize=8)
    fig.suptitle("Depth and composition sensitivity: equal-weight mean of 12 niches")
    fig.tight_layout();figure(fig,"04_observed_covariate_sensitivity")

    for rep in ("rep1","rep2"):
        spatial={day:read(tables/f"spatial_Day{day}_{rep}.csv") for day in (4,7,10)}
        for mode,programs in [("programs",IDS),("focal",FOCAL)]:
            if mode=="focal" and rep=="rep2": continue
            fig,axes=plt.subplots(len(programs),3,figsize=(12,3.3*len(programs)))
            for i,gp in enumerate(programs):
                limits=np.quantile(np.concatenate([v[gp] for v in spatial.values()]),[.02,.98])
                for j,day in enumerate((4,7,10)):
                    d=spatial[day];ax=axes[i,j]
                    im=ax.scatter(d.x,d.y,c=d[gp],s=1,cmap="viridis",vmin=limits[0],vmax=limits[1],rasterized=True)
                    ax.set_aspect("equal");ax.invert_yaxis();ax.set_axis_off();ax.set_title(f"{gp} | Day {day}")
                fig.colorbar(im,ax=list(axes[i,:]),fraction=.015,pad=.01,label="Observed score")
            fig.suptitle(f"{rep}: spatial programs (100 um parent means; common color scale per GP)",y=.93)
            figure(fig,f"05_spatial_{mode}_{rep}")

    corr=read(tables/"score_partial_correlations.csv")
    overlap=read(tables/"top100_overlap.csv")
    fig,axes=plt.subplots(1,3,figsize=(16,4))
    matrix=overlap.pivot(index="gp1",columns="gp2",values="intersection").reindex(index=IDS,columns=IDS)
    im=axes[0].imshow(matrix,vmin=0,vmax=100,cmap="Blues")
    axes[0].set(xticks=range(6),xticklabels=IDS,yticks=range(6),yticklabels=IDS,title="Top-100 gene overlap")
    for (i,j),v in np.ndenumerate(matrix):
        axes[0].text(j,i,f"{v:.0f}",ha="center",va="center",fontsize=9,color="white" if v>60 else "black")
    fig.colorbar(im,ax=axes[0],fraction=.045,pad=.04,label="Shared genes")
    for ax,metric,title in zip(axes[1:],["spearman","residual_rank_correlation"],["Raw rank correlation","After depth, cell label and niche adjustment"]):
        matrix=corr.groupby(["gp1","gp2"])[metric].median().unstack().reindex(index=IDS,columns=IDS)
        im=ax.imshow(matrix,vmin=-1,vmax=1,cmap="RdBu_r")
        ax.set(xticks=range(6),xticklabels=IDS,yticks=range(6),yticklabels=IDS,title=title)
        for (i,j),v in np.ndenumerate(matrix): ax.text(j,i,f"{v:.2f}",ha="center",va="center",fontsize=8,color="white" if abs(v)>.65 else "black")
    fig.colorbar(im,ax=list(axes[1:]),fraction=.025,pad=.04,label="Correlation");figure(fig,"06_program_dependency")

    guide_order=sorted(events.guide.unique())
    for metric,title,name in [
        ("delta_peak_day","Peak day difference (guide - NTC)","peak_shift"),
        ("delta_amp50_duration","Within-curve half-amplitude duration difference (guide - NTC)","shape_duration"),
        ("relative_auc_delta","Relative AUC difference (guide / NTC - 1)","auc")]:
        # The symmetric color range spans all finite events without clipping.
        limit=max(float(np.abs(events[metric]).max()),1e-8)
        for mode,programs in [("focal",FOCAL),("all",IDS)]:
            nr=1 if mode=="focal" else 2
            fig,axes=plt.subplots(nr,3,figsize=(18,11*nr),sharey=True,squeeze=False)
            fig.subplots_adjust(left=.10,right=.94,bottom=.26 if nr==1 else .14,
                                top=.90 if nr==1 else .94,hspace=.55,wspace=.12)
            for ax,gp in zip(axes.flat,programs):
                sub=events[events.gp.eq(gp)]
                mat=sub.pivot(index="guide",columns="niche_id",values=metric).reindex(index=guide_order,columns=range(12))
                cmap=LinearSegmentedColormap.from_list("blue_white_red",["#2166ac","white","#b2182b"],N=257)
                cmap.set_bad("white")
                im=ax.imshow(mat,aspect="auto",cmap=cmap,vmin=-limit,vmax=limit,interpolation="nearest")
                ax.set(title=gp,xticks=range(12),xticklabels=[niche_label(i) for i in range(12)],
                       yticks=range(len(guide_order)),yticklabels=guide_order)
                ax.tick_params(axis="x",rotation=90,labelsize=8)
                ax.tick_params(axis="y",labelsize=9)
            fig.colorbar(im,ax=list(axes.flat),fraction=.02,pad=.02,label="Relative difference" if name=="auc" else "Days")
            fig.suptitle(title,y=.97,fontsize=15)
            fig.text(.10,.02,"All computed guide-niche events. Niche names follow SPAC-seq spatial annotations.\nBlank cells: trajectories unavailable.",fontsize=10)
            figure(fig,f"07_guide_{name}"+("_all" if mode=="all" else ""))

    cases=[("sgWipf1","GP1",0),("sgWipf1","GP1",7),("sgTmem64","GP1",7),
           ("sgGata3","GP3",0),("sgGata3","GP3",11),("sgSrgn","GP3",2),
           ("sgMark3","GP6",2),("sgGlb1l2","GP6",0),("sgTmem64","GP6",7)]
    fig,axes=plt.subplots(3,3,figsize=(16,12),sharex=True,sharey=True)
    case_rows=[];normalized_rows=[]
    for ax,(guide,gp,niche) in zip(axes.flat,cases):
        g=guides[guides.guide.eq(guide)&guides.gp.eq(gp)&guides.niche_id.eq(niche)].sort_values("day")
        n=guides[guides.guide.eq(NTC)&guides.gp.eq(gp)&guides.niche_id.eq(niche)].sort_values("day")
        r=events[events.guide.eq(guide)&events.gp.eq(gp)&events.niche_id.eq(niche)].iloc[0]
        case_rows.append(r)
        for condition,curve in [(NTC,n),(guide,g)]:
            normalized=normalize(curve.score)
            ax.plot(curve.day,normalized,color="#333333" if condition==NTC else COLORS[gp],
                    ls="-" if condition==NTC else "--",lw=2,label="NTC" if condition==NTC else guide)
            normalized_rows.extend({"case_guide":guide,"condition":condition,"gp":gp,"niche_id":niche,
                                    "day":float(day),"score":float(score),"normalized_score":float(value)}
                                   for day,score,value in zip(curve.day,curve.score,normalized))
        ax.set(title=f"{guide} | {gp}\n{niche_label(niche)}",xticks=range(4,11),yticks=[0,.5,1],
               ylim=(-.03,1.03),xlabel="Day",ylabel="Normalized program score")
        ax.text(.5,-.24,f"Peak {r.delta_peak_day:+.1f} d; half-amplitude duration {r.delta_amp50_duration:+.2f} d",
                transform=ax.transAxes,fontsize=9,ha="center")
    save(pd.DataFrame(case_rows).merge(annotations,on="niche_id",validate="many_to_one"),"representative_guide_cases")
    save(pd.DataFrame(normalized_rows).merge(annotations,on="niche_id",validate="many_to_one"),"representative_guide_curves_normalized")
    fig.suptitle("Guide-associated program trajectories | independent 0-1 scaling",fontsize=16,y=.99)
    fig.legend(handles=[Line2D([],[],color="#333333",lw=2,label="NTC"),
                        Line2D([],[],color="#333333",ls="--",lw=2,label="Guide")],
               loc="upper center",bbox_to_anchor=(.5,.965),ncol=2,frameon=False)
    fig.tight_layout(rect=(0,.02,1,.96),h_pad=4);figure(fig,"08_guide_cases_normalized")

    # Remove superseded presentations so the review cannot show conflicting styles.
    for stem in ("03_focal_activity_windows","08_guide_cases_raw_scale",
                 "03_all_niches_activation_windows_q80","07_guide_q80_duration",
                 "07_guide_q80_duration_all","07_guide_shared_duration","07_guide_shared_duration_all"):
        for ext in ("png","svg"): (OUT/"figures"/f"{stem}.{ext}").unlink(missing_ok=True)
    legacy_windows=OUT/"figures/activation_windows/q80"
    if legacy_windows.exists():
        for ext in ("png","svg"):
            for path in legacy_windows.glob(f"niche_N*.{ext}"): path.unlink()
        if not any(legacy_windows.iterdir()): legacy_windows.rmdir()
    (tables/"guide_eligible_events.csv").unlink(missing_ok=True)

    from html import escape
    figure_index=manuscript_figure_index()
    figure_index["png"]=figure_index.figure_stem.map(lambda x:f"figures/{x}.png")
    figure_index["svg"]=figure_index.figure_stem.map(lambda x:f"figures/{x}.svg")
    save(figure_index,"manuscript_figure_index")
    cards=[]
    for row in figure_index.itertuples():
        title=f"{row.citation} | {row.description}"
        cards.append(f'<section><h2>{escape(title)}</h2><a href="{row.svg}">SVG</a> · <a href="{row.png}">PNG</a><img loading="lazy" src="{row.png}" alt="{escape(title)}"></section>')
    niche_key=annotations[["paper_niche","niche_name_zh","niche_label","paper_functional_class"]].rename(
        columns={"paper_niche":"Niche","niche_name_zh":" ","niche_label":" ",
                 "paper_functional_class":""}).to_html(index=False,escape=True,border=0)
    (OUT/"review.html").write_text('<!doctype html><html lang="zh"><meta charset="utf-8"><title>SPAC-seq gene-program dynamics</title><style>body{font:16px system-ui;margin:35px auto;max-width:1500px;color:#223}img{max-width:100%}section{margin:35px 0;border-top:1px solid #ddd}h1{font-size:26px}h2{font-size:19px}td,th{padding:6px 14px;text-align:left;border-bottom:1px solid #ddd}</style><h1> </h1><p>  guide/NTC  normalized  0–1 Activation windows   niche   GP normalized  ≥0.5 Guide  </p><p><a href="tables/manuscript_figure_index.csv"> </a> · <a href="tables/guide_all_events_summary.csv">  guide  </a> · <a href="tables/niche_program_context.csv">  niche  </a></p><h2>Niche  </h2><p>  SPAC-seq   Fig. 3E   Fig. S4B  GP  </p>'+niche_key+''.join(cards)+'</html>')


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--steps",default="enrichment,observed,dynamics,guide")
    parser.add_argument("--gsea",action="store_true")
    args=parser.parse_args()
    load,panel,mapping,labelmap=inputs()
    for step in args.steps.split(","):
        print("STEP",step,flush=True)
        if step=="enrichment": enrichment(load,panel,args.gsea)
        elif step=="observed": observed(load,panel); composition()
        elif step=="dynamics": dynamics(mapping,labelmap)
        elif step=="guide": guide_metrics(mapping,labelmap)
        elif step=="covariates": covariate_checks(load,panel)
        elif step=="plots": plots()
        else: raise ValueError(step)
    manifest=OUT/"manifest.json"
    old=json.loads(manifest.read_text()) if manifest.exists() else {}
    files={x["path"]:x for x in old.get("inputs",[])}
    for path in INPUTS:
        if OUT not in path.parents:
            files[str(path)]={"path":str(path),"sha256":sha(path)}
    manifest.write_text(json.dumps({"run":RUN,"python":platform.python_version(),
                                   "script_sha256":sha(Path(__file__)),"inputs":list(files.values()),
                                   "presentation_revision":"20261124a",
                                   "activity_window":"All activity windows and duration differences use each curve's own min + 0.5 * (max - min) threshold over Day 4-10; all disjoint intervals contribute to duration.",
                                   "niche_annotations":"Inherited SPAC-seq spatial functional annotations (Fig. 3E and Fig. S4B), distinct from NMF program definitions.",
                                   "guide_analysis":"All computed events; no coverage, boundary, identifiability or recovery filtering. Missing trajectories are not imputed.",
                                   "curve_display":"Each trajectory independently min-max scaled over Day 4-10; no observed anchors on dense plots.",
                                   "notes":"Original loadings and predictions reused; no new DynaST training. Native mouse ORA BH across six GP and three libraries per scenario."},indent=2)+"\n")


if __name__=="__main__":
    main()
