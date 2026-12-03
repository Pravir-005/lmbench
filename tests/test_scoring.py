import pytest

from lmbench.scoring import (
    PROFILES,
    Constraints,
    default_budget,
    explain,
    quality_score,
    rank,
    recommend,
    score_entry,
    violations,
)
from tests.helpers import HARDWARE, entry, suites_dict

BAL = PROFILES["balanced"]


def test_speed_score_scales_and_caps():
    assert score_entry(entry("m", tps=15), BAL, target_tps=30).speed == pytest.approx(0.5)
    assert score_entry(entry("m", tps=90), BAL, target_tps=30).speed == 1.0


def test_memory_score_uses_footprint_against_budget():
    assert score_entry(entry("m", total_gb=2), BAL, budget_gb=4).memory == pytest.approx(0.5)
    assert score_entry(entry("m", total_gb=6), BAL, budget_gb=4).memory == 0.0     # does not fit: no credit


def test_quality_uses_profile_suite_weights():
    e = {"model": "m", "quality": {"suites": {**suites_dict(0.0), "coding": {"score": 1.0}}}}
    assert quality_score(e, PROFILES["coding"]) == pytest.approx(0.5)     # coding suite counts 50%
    assert quality_score(e, BAL) == pytest.approx(0.2)                    # all five suites equal


def test_missing_parts_are_dropped_and_noted():
    r = score_entry(entry("m", quality=None, tps=30), BAL, target_tps=30, budget_gb=None)
    assert r.quality is None and "no quality data" in r.notes
    assert r.score == pytest.approx(1.0)                    # only speed existed, and it is perfect
    assert score_entry({"model": "empty"}, BAL).score is None


def test_truncated_quality_is_flagged_as_lower_bound():
    r = score_entry(entry("m", truncated=2), BAL)
    assert any("lower bound" in n for n in r.notes)
    assert not any("lower bound" in n for n in score_entry(entry("m"), BAL).notes)


def test_profiles_change_the_winner():
    slow_good = entry("slow_good", quality=1.0, tps=6)
    fast_weak = entry("fast_weak", quality=0.5, tps=60)
    entries = {e["model"]: e for e in (slow_good, fast_weak)}
    assert rank(entries, PROFILES["interactive"])[0].model == "fast_weak"
    assert rank(entries, PROFILES["coding"])[0].model == "slow_good"


def test_unscorable_models_sort_last():
    ranked = rank({"a": entry("a"), "z": {"model": "z"}}, BAL)
    assert [r.model for r in ranked] == ["a", "z"] and ranked[-1].score is None


def test_default_budget_prefers_limit_then_gpu_then_ram():
    assert default_budget(HARDWARE, 3.0) == 3.0
    assert default_budget(HARDWARE) == 4.0
    assert default_budget({"gpus": [], "ram_total_gb": 16.0}) == 16.0
    assert default_budget({}) is None


def test_constraints_filter_with_reasons():
    big = score_entry(entry("big", total_gb=6, vram_gb=3, tps=8, ram_gb=5, quality=0.9), BAL, budget_gb=4)
    ok = score_entry(entry("ok", total_gb=3, vram_gb=3, tps=25, ram_gb=1, quality=0.7), BAL, budget_gb=4)
    assert violations(ok, Constraints(max_vram=4, max_ram=2, min_tps=20, min_quality=0.6)) == []
    why = violations(big, Constraints(max_vram=4, max_ram=2, min_tps=20, min_quality=0.95))
    assert len(why) == 4 and any("VRAM" in w for w in why) and any("tok/s" in w for w in why)
    eligible, rejected = recommend([big, ok], Constraints(max_vram=4))
    assert [r.model for r in eligible] == ["ok"] and rejected[0][0].model == "big"


def test_missing_data_cannot_pass_a_constraint():
    r = score_entry({"model": "m", "quality": entry("m")["quality"]}, BAL)
    assert violations(r, Constraints(min_tps=10)) == ["no speed data to check --min-tps"]
    eligible, rejected = recommend([score_entry({"model": "z"}, BAL)], Constraints())
    assert eligible == [] and rejected[0][1] == ["no data to score"]


def test_explain_cites_measured_numbers():
    text = explain(score_entry(entry("qwen", tps=8.14, total_gb=6.2, vram_gb=4.65, quality=0.96), BAL))
    assert "qwen" in text and "96%" in text and "8.1 tok/s" in text and "6.2 GB" in text and "25% offloaded" in text
    assert "fully on the GPU" in explain(score_entry(entry("m"), BAL))


def test_quality_gate_stops_fast_useless_models_from_winning():
    tiny = entry("tiny", quality=0.30, tps=90, total_gb=1.0, vram_gb=1.0)
    strong = entry("strong", quality=0.95, tps=8, total_gb=6.0, vram_gb=4.0)
    ranked = rank({"tiny": tiny, "strong": strong}, BAL, budget_gb=4)
    assert ranked[0].model == "strong"
    assert any("score reduced" in n for n in ranked[1].notes)


def test_zero_quality_scores_zero_and_missing_quality_is_not_gated():
    assert score_entry(entry("m", quality=0.0, tps=90), BAL, budget_gb=4).score == 0.0
    r = score_entry(entry("m", quality=None, tps=90), BAL, budget_gb=4)
    assert r.score and not any("reduced" in n for n in r.notes)


def test_quality_at_the_floor_is_not_penalised():
    full = score_entry(entry("a", quality=0.60), BAL, budget_gb=4)
    assert not any("reduced" in n for n in full.notes)
