import json

import numpy as np
import pandas as pd

from dynast.scripts import spac_program_animation as animation


def _table():
    rows = []
    for time in (0.0, 1.0):
        for domain in (0, 1):
            for program, offset in (("IFN_signaling", 0.0), ("ROS_oxidative_stress", 1.0)):
                rows.append({"time": time, "domain": domain,
                             "program": program, "score": time + domain + offset})
    return pd.DataFrame(rows)


def test_load_domain_scores_rejects_duplicate_rows(tmp_path):
    table = _table()
    table = pd.concat([table, table.iloc[[0]]], ignore_index=True)
    path = tmp_path / "scores.csv"
    table.to_csv(path, index=False)
    try:
        animation.load_domain_scores(path, ["IFN_signaling"])
    except ValueError as exc:
        assert "duplicate" in str(exc)
    else:
        raise AssertionError("duplicate score rows should fail validation")


def test_score_lookup_broadcasts_domains():
    table = _table()
    lookup = animation._score_lookup(table, ["IFN_signaling", "ROS_oxidative_stress"])
    assert np.allclose(lookup[(1.0, "IFN_signaling")], [1.0, 2.0])
    assert np.allclose(lookup[(0.0, "ROS_oxidative_stress")], [1.0, 2.0])


def test_render_animation_writes_panel_and_program_gifs(tmp_path, monkeypatch):
    score_path = tmp_path / "scores.csv"
    _table().to_csv(score_path, index=False)
    monkeypatch.setattr(
        animation, "section_coordinates",
        lambda raw_dir, sample, n_shells: (
            np.asarray([[0, 0], [1, 0], [0, 1], [1, 1]], dtype=np.float32),
            np.asarray([0, 1, 0, 1], dtype=np.int32),
        ),
    )
    out = tmp_path / "out"
    manifest = animation.render_animation(
        score_path, tmp_path, out,
        programs=["IFN_signaling", "ROS_oxidative_stress"],
        max_points=0, dump_frames=True, duration=0.01,
    )
    assert len(manifest["times_normalized"]) == 2
    assert (out / "programs_spatial.gif").exists()
    assert (out / "program_IFN_signaling.gif").exists()
    assert len(list((out / "frames").glob("frame_*.png"))) == 2
    assert json.loads((out / "manifest.json").read_text())["n_points"] == 4
