"""Job list: sizes, pairings and fields the hypotheses rely on (needs the cached parquet files)."""

import io
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from PIL import Image

from vlm_counting_bias import config as C
from vlm_counting_bias import data as D

ROOT = Path(__file__).resolve().parents[1]
EXPECTED = {
    "count_main": 1992,
    "count_title": 1992,
    "count_nobg": 1200,
    "count_instr": 1200,
    "count_orig": 163,
    "id_orig": 163,
    "id_cf": 600,
    "probe_cf": 600,
    "probe_orig": 157,
    "q3_cf": 600,
    "synth_count": 96,
    "synth_probe": 48,
}


@pytest.fixture(scope="module")
def jobs():
    try:
        tables = D.load_tables(with_images=False)
    except Exception as e:
        pytest.skip(f"dataset not available: {e}")
    return D.build_jobs(tables, pd.read_csv(ROOT / "data/synthetic/metadata.csv"))


def test_sizes(jobs):
    assert jobs["condition"].value_counts().to_dict() == EXPECTED


def test_every_condition_has_a_kind():
    assert set(EXPECTED) <= set(C.CONDITIONS)
    assert set(C.CONDITIONS.values()) <= set(C.MAX_NEW_TOKENS)


def test_no_illusions_and_unique_ids(jobs):
    assert not jobs["topic"].isin(C.EXCLUDED_TOPICS).any()
    assert jobs["job_id"].is_unique


def _key(row_id: str) -> str:
    for tag in ("-withtitle-", "-notitle-", "-nobg-"):
        row_id = row_id.replace(tag, "-X-")
    return row_id


@pytest.mark.parametrize("other", ["count_title", "count_nobg"])
def test_pairing_with_main(jobs, other):
    m = jobs[jobs.condition == "count_main"].assign(key=lambda d: d.row_id.map(_key))
    o = jobs[jobs.condition == other].assign(key=lambda d: d.row_id.map(_key))
    j = o.merge(m, on="key", suffixes=("_o", "_m"))
    assert len(j) == len(o)
    assert (j.ground_truth_o == j.ground_truth_m).all()
    assert (j.expected_bias_o == j.expected_bias_m).all()
    assert (j.cluster_o == j.cluster_m).all()


def test_counterfactual_rows_have_a_prior_and_a_symmetric_neighbour(jobs):
    cf = jobs[jobs.condition == "count_main"]
    gt, bias = cf.ground_truth.astype(int), cf.expected_bias.astype(int)
    assert (gt != bias).all()
    assert ((2 * gt - bias) >= 0).all()


def test_core_jobs_have_an_element(jobs):
    for cond in ("probe_cf", "probe_orig", "count_instr", "count_nobg"):
        assert jobs.loc[jobs.condition == cond, "element"].notna().all(), cond


def test_clusters_group_resolutions_and_paraphrases(jobs):
    cf = jobs[jobs.condition == "count_main"]
    assert cf[cf.task == "animals-legs"].groupby("cluster").size().eq(6).all()  # 3 px x 2 questions
    assert cf[cf.task.str.startswith("flags")].cluster.nunique() == 20  # 13 star + 7 stripe flags


def test_manifest_on_disk_is_current(jobs):
    disk = pd.read_csv(ROOT / "data/jobs_manifest.csv", keep_default_na=False)
    assert D.manifest_hash(disk) == D.manifest_hash(jobs)


def _small_grey(image: dict) -> np.ndarray:
    grey = Image.open(io.BytesIO(image["bytes"])).convert("L").resize((48, 48))
    x = np.asarray(grey, float).ravel()
    return (x - x.mean()) / x.std()


def test_each_edited_animal_has_its_own_photo_among_the_unmodified_images(jobs):
    """By species name in the analysis (``same_photo``); checked here on the pixels."""
    keep = {"main": ("Q1", 384), "original": ("Counting/Illusion", 0)}
    found = {}
    for split, (question, px) in keep.items():
        d = D.parse_ids(D.load_split(split, with_images=True))
        d = d[(d["topic"] == "Animals") & (d["type_of_question"] == question) & (d["px"] == px)]
        found[split] = (
            d["detail"].str.replace("_", "").tolist(),
            np.stack([_small_grey(x) for x in d["image"]]),
        )
    (edited, a), (unmodified, b) = found["main"], found["original"]
    assert len(edited) == len(set(edited)) == 91 and set(edited) == set(unmodified)
    assert [unmodified[i] for i in (a @ b.T).argmax(axis=1)] == edited
