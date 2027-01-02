"""Full analysis on simulated outputs: estimates must recover the known rates."""

import pytest

import simulate as SIM


@pytest.fixture(scope="module")
def summary(sim_run):
    return sim_run["summary"]


def test_h1_recovers_prior_share(summary):
    for r in summary["models"].values():
        assert r["h1"]["share"] == pytest.approx(SIM.TRUE_SHARE, abs=0.04)
        assert r["h1"]["share_lo"] < SIM.TRUE_SHARE < r["h1"]["share_hi"]
        assert r["h1"]["verdict"] == "supported"
        single = r["h1_one_per_image"]  # one resolution of three, one wording of two
        assert single["share"] == pytest.approx(SIM.TRUE_SHARE, abs=0.08)
        assert 6 * single["n_wrong"] == pytest.approx(r["h1"]["n_wrong"], rel=0.1)


def test_accuracy_by_resolution(summary):
    for r in summary["models"].values():
        for px, p in SIM.P_MAIN.items():
            assert r["acc_main_by_px"][px] == pytest.approx(p, abs=0.06)


def test_h2_recovers_detection_and_false_alarms(summary):
    for r in summary["models"].values():
        h = r["h2"]
        assert h["det_est"] == pytest.approx(SIM.P_DET_FAILED, abs=0.12)
        assert h["fa_est"] == pytest.approx(SIM.P_FA_ORIG, abs=0.07)
        assert h["det_on_correct"] == pytest.approx(SIM.P_DET_OTHER, abs=0.15)
        assert h["same_photo"]["n"] == h["n_failed_by_topic"]["Animals"]  # every photo is found
        assert h["same_photo"]["diff"] == pytest.approx(SIM.P_DET_FAILED - SIM.P_FA_ORIG, abs=0.15)
        assert h["verdict"].startswith("supported")


def test_h3_and_h4_effects(summary):
    for r in summary["models"].values():
        assert r["h3"]["diff"] == pytest.approx(SIM.SHIFT["count_title"], abs=0.04)
        assert r["h3"]["verdict"] == "supported"
        h4 = r["h4"]
        assert h4["gain_bg"]["diff"] == pytest.approx(SIM.SHIFT["count_nobg"], abs=0.07)
        assert h4["gain_instr"]["diff"] == pytest.approx(SIM.SHIFT["count_instr"], abs=0.07)
        assert h4["gain_res"]["diff"] == pytest.approx(SIM.P_MAIN[1152] - SIM.P_MAIN[384], abs=0.08)
        assert h4["h4a_bg_vs_instr"]["verdict"] == "supported"


def test_synthetic_familiar_vs_cue_removed(summary):
    for r in summary["models"].values():
        s = r["synthetic"]
        assert s["acc_modified_familiar"] < s["acc_modified_cue_removed"]
        assert s["fam_minus_neu"]["diff"] == pytest.approx(-0.4, abs=0.25)


def test_extraction_quality_reported(summary):
    for q in summary["quality"].values():
        main = next(x for x in q if x["condition"] == "count_main")
        assert main["readable"] == pytest.approx(1.0)
        assert 0.15 < main["fallback"] < 0.35  # one format in four has no braces
