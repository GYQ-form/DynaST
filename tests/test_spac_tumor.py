import numpy as np
from scipy import sparse as sp

from dynast.data.spac_seq import SpacSection
import dynast.data.spac_tumor as loader


def _section(sample):
    day = int(sample.split("_")[0][3:])
    rep = sample.split("_")[1]
    n, g = 40, 6
    coords = np.array([(i % 8 * 20, i // 8 * 20) for i in range(n)], dtype=np.int64)
    scale = 1 if rep == "rep1" else 10
    counts = sp.csr_matrix(np.tile([scale, scale, 0, 0, 0, 0], (n, 1)))
    guides = np.zeros((n, 2), dtype=np.int32)
    guides[:, 0] = 4
    guide_counts = sp.csr_matrix(guides)
    return SpacSection(
        sample=sample, day=day, replicate=rep, counts=counts,
        genes=np.array([f"g{i}" for i in range(g)]), coords=coords,
        bin_ids=np.array([f"b{i}" for i in range(n)]),
        cell_type=np.full(n, "", dtype=object),
        niche=np.arange(n, dtype=np.int16) % 2,
        guides=np.array(["sgA", "sgB"]), guide_counts=guide_counts,
        meta={"bin100_id": np.array([str(i // 5) for i in range(n)])},
    )


def test_spac_contract_and_slice_normalization(monkeypatch):
    monkeypatch.setattr(loader, "load_section", lambda root, sample, **kw: _section(sample))
    adatas, meta = loader.load_spac_tumor(raw_dir="/unused", n_input_genes=None)
    assert len(adatas) == 3
    assert meta["time_points"] == [0.0, 0.5, 1.0]
    assert meta["guide_names"] == ["sgA", "sgB"]
    for a, t in zip(adatas, (0.0, 0.5, 1.0)):
        assert {"feat", "spatial"} <= set(a.obsm)
        assert {"domain", "time", "time_idx", "size_factor", "replicate", "guide",
                "cell_type", "bin100", "depth_bin"} <= set(a.obs)
        assert np.allclose(a.obs["time"].to_numpy(), t)
        assert a.obsm["feat"].dtype == np.float32
    # rep1 and rep2 differ by 10x raw depth but have identical composition:
    # slice-local normalisation must make their features equal.
    left = adatas[0].obsm["feat"][:40]
    right = adatas[0].obsm["feat"][40:]
    if hasattr(left, "toarray"):
        left, right = left.toarray(), right.toarray()
    assert np.allclose(left, right, atol=1e-5)


def test_shell_guide_and_replicate_filter(monkeypatch):
    monkeypatch.setattr(loader, "load_section", lambda root, sample, **kw: _section(sample))
    adatas, meta = loader.load_spac_tumor(raw_dir="/unused", replicate="rep1", domain_scheme="shell")
    assert all(set(a.obs["replicate"]) == {"rep1"} for a in adatas)
    assert set(adatas[0].obs["domain"]) == set(range(10))
    assert set(adatas[0].obs["guide"]) == {"sgA"}
    assert meta["n_domains"] == 10


def test_global_domain_ignores_niche_labels_and_unassigned_bins(monkeypatch):
    def fake(root, sample, **kwargs):
        sec = _section(sample)
        sec.niche[0] = -1
        return sec

    monkeypatch.setattr(loader, "load_section", fake)
    adatas, meta = loader.load_spac_tumor(
        raw_dir="/unused", replicate="rep1", domain_scheme="global", n_input_genes=None,
    )
    assert meta["domain_names"] == ["global_0"]
    assert meta["n_domains"] == 1
    assert all(a.n_obs == 40 for a in adatas)
    assert all(set(a.obs["domain"].astype(int)) == {0} for a in adatas)


def test_niche_shell_sparse_presence(monkeypatch):
    monkeypatch.setattr(loader, "load_section", lambda root, sample, **kw: _section(sample))
    adatas, meta = loader.load_spac_tumor(raw_dir="/unused", domain_scheme="niche_shell", min_cross_bins=50)
    assert all(a.n_obs > 0 for a in adatas)
    assert meta["niche_shell_presence_mask"]
    assert any(bool(v) is False for v in meta["niche_shell_presence_mask"].values())


def test_guide_stratified_preserves_ntc_floor(monkeypatch):
    def fake(root, sample, **kwargs):
        sec = _section(sample)
        sec.guides = np.array(["sgnon-targeting", "sgA"])
        return sec
    monkeypatch.setattr(loader, "load_section", fake)
    adatas, _ = loader.load_spac_tumor(raw_dir="/unused", replicate="rep1",
                                        n_input_genes=None, max_cells_per_period=10,
                                        guide_stratified=True, guide_floor=8, seed=3)
    # All fake bins are NTC; the requested floor is therefore attainable.
    assert all(int((a.obs["guide"].astype(str) == "sgnon-targeting").sum()) >= 8
               for a in adatas)


def test_20um_exclusive_uses_direct_single_guide_assignments(monkeypatch):
    def fake(root, sample, **kwargs):
        sec = _section(sample)
        guide_counts = np.zeros((sec.n_bins, 2), dtype=np.int32)
        guide_counts[0, 0] = 2       # direct sgA
        guide_counts[1, :] = 2       # ambiguous multi-guide
        guide_counts[3:, 1] = 2      # direct sgB
        sec.guide_counts = sp.csr_matrix(guide_counts)
        return sec

    monkeypatch.setattr(loader, "load_section", fake)
    adatas, meta = loader.load_spac_tumor(
        raw_dir="/unused", replicate="rep1", n_input_genes=None,
        guide_assignment="20um_exclusive",
    )
    labels = adatas[0].obs["guide"].astype(str).to_numpy()
    assert labels[:4].tolist() == ["sgA", "", "", "sgB"]
    assert meta["guide_assignment"] == "20um_exclusive"


def test_unassigned_niche_does_not_create_model_domain(monkeypatch):
    def fake(root, sample, **kwargs):
        sec = _section(sample)
        sec.niche[0] = -1
        return sec

    monkeypatch.setattr(loader, "load_section", fake)
    adatas, meta = loader.load_spac_tumor(
        raw_dir="/unused", replicate="rep1", domain_scheme="niche",
        n_input_genes=None,
    )
    assert meta["domain_names"] == ["niche_0", "niche_1"]
    assert all(a.n_obs == 39 for a in adatas)
    assert all(set(a.obs["domain"].astype(int)) == {0, 1} for a in adatas)
