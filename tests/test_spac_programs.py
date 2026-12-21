import numpy as np

from dynast.cli.spac_dense import parse_times
from dynast.contrib.spac_seq import PAPER_LABEL_MARKERS, align_components


def test_dense_time_parser():
    assert np.allclose(parse_times("0:1:5"), np.linspace(0, 1, 5))
    assert np.allclose(parse_times("0,0.5,1"), [0, 0.5, 1])


def test_program_alignment_is_one_to_one():
    genes = sorted({g for values in PAPER_LABEL_MARKERS.values() for g in values})
    loadings = np.full((6, len(genes)), 0.001, dtype=float)
    for k, marker_genes in enumerate(PAPER_LABEL_MARKERS.values()):
        for gene in marker_genes:
            loadings[k, genes.index(gene)] = 1.0
    aligned, _ = align_components(loadings, genes, min_score=0.5)
    assert len(aligned) == 6
    assert aligned["paper_label"].nunique() == 6
    assert aligned["aligned"].all()
