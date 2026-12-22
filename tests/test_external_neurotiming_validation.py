import json
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd
import pytest
import scipy.sparse as sp

from reproducibility.fig4_mouse_embryo.external_neurotiming_validation import (
    _extract_gene_values,
    half_rise_age,
    parse_author_day,
    plot_validation,
    read_dynast_prediction_ages,
    select_plot_ages,
)


def test_parse_author_day_labels():
    assert parse_author_day("E0975") == pytest.approx(9.75)
    assert parse_author_day("E1433.3") == pytest.approx(14.333)
    assert parse_author_day("E0800-E0850") == pytest.approx(8.25)
    assert np.isnan(parse_author_day("P0000"))


def test_half_rise_age_interpolates():
    assert half_rise_age(np.array([9.0, 10.0, 11.0]), np.array([0., 2., 4.])) == pytest.approx(10.0)
    assert np.isnan(half_rise_age(np.array([9.0]), np.array([1.0])))


def test_extract_gene_values_reads_sparse_h5ad(tmp_path: Path):
    frame = ad.AnnData(
        X=sp.csr_matrix(np.asarray([[1., 0., 2.], [0., 3., 0.]], dtype=np.float32)),
        obs=pd.DataFrame({
            "cell_type": ["sympathetic neuron", "sensory neuron of dorsal root ganglion"],
            "author_day": ["E1000", "E1050"],
            "donor_id": ["embryo_1", "embryo_2"],
        }),
        var=pd.DataFrame({"feature_name": ["Tubb3", "Mapt", "Other"]}),
    )
    path = tmp_path / "fixture.h5ad"
    frame.write_h5ad(path)
    extracted = _extract_gene_values(path)
    assert extracted["Tubb3"].tolist() == pytest.approx([1.0, 0.0])
    assert extracted["Mapt"].tolist() == pytest.approx([0.0, 3.0])
    assert extracted["age"].tolist() == pytest.approx([10.0, 10.5])


def test_plot_validation_writes_pairwise_figures(tmp_path: Path):
    rows = []
    summary_rows = []
    for gene in ("Tubb3", "Mapt"):
        for domain, offset in (("Brain", 0.0), ("DRG", 0.1), ("Sympathetic nerve", 0.2)):
            for age, expression in ((9.0, offset), (10.0, 1.0 + offset)):
                rows.append({
                    "gene": gene,
                    "domain": domain,
                    "age": age,
                    "expression": expression,
                    "n_cells": 20,
                    "n_donors": 2,
                })
            summary_rows.append({"gene": gene, "domain": domain, "t50": 9.5})
    plot_validation(pd.DataFrame(rows), pd.DataFrame(summary_rows),
                    tmp_path / "external_neurotiming")
    for suffix in ("brain_sympathetic", "drg_sympathetic"):
        assert (tmp_path / f"external_neurotiming_{suffix}.png").exists()
        assert (tmp_path / f"external_neurotiming_{suffix}.svg").exists()


def test_select_plot_ages_matches_dynast_manifest(tmp_path: Path):
    manifest = tmp_path / "manifest.json"
    manifest.write_text(json.dumps({"times": [{"age": 10.5}, {"age": 9.5}]}))
    ages = read_dynast_prediction_ages(manifest)
    assert ages.tolist() == pytest.approx([9.5, 10.5])
    curves = pd.DataFrame({"age": [9.0, 9.5, 10.0, 10.5, 11.0]})
    assert select_plot_ages(curves, ages)["age"].tolist() == pytest.approx([9.5, 10.5])
