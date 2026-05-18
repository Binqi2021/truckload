"""test_cargo_scorer.py — L1 单规则测试：评分排序"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from agent.cargo_feature_builder import CargoFeatures
from agent.cargo_scorer import CargoScorer, default_cargo_score, profit_density_score


def _base_item(cargo_id="C001", price=5000, distance_km=60.0) -> dict:
    return {
        "cargo": {
            "cargo_id": cargo_id,
            "cargo_name": "电子产品",
            "start": {"lat": 31.0, "lng": 121.0},
            "end": {"lat": 32.0, "lng": 122.0},
            "load_time": ["2026-03-02 08:00:00", "2026-03-02 20:00:00"],
            "cost_time_minutes": 120,
            "price": price,
        },
        "distance_km": distance_km,
    }


def _features(cargo_id="C001", price=5000, distance_km=60.0) -> CargoFeatures:
    return CargoFeatures(
        _base_item(cargo_id, price, distance_km),
        current_sim_minutes=1920,
        reposition_speed_kmh=60.0,
        cost_per_km=1.5,
    )


# ── 空列表 ──

def test_score_and_rank_empty():
    scorer = CargoScorer()
    assert scorer.score_and_rank([]) == []


def test_select_best_empty():
    scorer = CargoScorer()
    assert scorer.select_best([]) is None


# ── 单个货源 ──

def test_score_and_rank_single():
    scorer = CargoScorer()
    feat = _features()
    result = scorer.score_and_rank([feat])
    assert len(result) == 1
    assert result[0][1].cargo_id == "C001"


# ── 降序排序 ──

def test_score_and_rank_descending():
    scorer = CargoScorer()
    feat_high = _features("C_HIGH", price=10000, distance_km=10.0)
    feat_low = _features("C_LOW", price=1000, distance_km=100.0)
    result = scorer.score_and_rank([feat_low, feat_high])
    assert result[0][1].cargo_id == "C_HIGH"
    assert result[0][0] > result[1][0]


# ── top_k 截断 ──

def test_score_and_rank_top_k():
    scorer = CargoScorer()
    feats = [_features(f"C{i}", price=1000 + i * 100) for i in range(10)]
    result = scorer.score_and_rank(feats, top_k=3)
    assert len(result) == 3


def test_score_and_rank_top_k_larger_than_input():
    scorer = CargoScorer()
    feats = [_features(f"C{i}") for i in range(3)]
    result = scorer.score_and_rank(feats, top_k=20)
    assert len(result) == 3


# ── select_best ──

def test_select_best():
    scorer = CargoScorer()
    feat_high = _features("C_BEST", price=10000, distance_km=5.0)
    feat_low = _features("C_WORST", price=500, distance_km=100.0)
    best = scorer.select_best([feat_low, feat_high])
    assert best is not None
    assert best.cargo_id == "C_BEST"


# ── 评分函数异常被跳过 ──

def test_scoring_exception_skipped():
    def bad_score(f):
        raise ValueError("boom")

    scorer = CargoScorer(score_func=bad_score)
    feats = [_features("C1"), _features("C2")]
    result = scorer.score_and_rank(feats)
    assert len(result) == 0  # 全部异常，全跳过


def test_scoring_partial_exception():
    call_count = 0

    def sometimes_bad(f):
        nonlocal call_count
        call_count += 1
        if f.cargo_id == "C_BAD":
            raise ValueError("boom")
        return profit_density_score(f)

    scorer = CargoScorer(score_func=sometimes_bad)
    feats = [_features("C_GOOD", price=5000), _features("C_BAD", price=8000), _features("C_OK", price=3000)]
    result = scorer.score_and_rank(feats)
    assert len(result) == 2
    ids = {r[1].cargo_id for r in result}
    assert "C_BAD" not in ids


# ── default_cargo_score 基本逻辑 ──

def test_default_score_shorter_total_higher():
    """总耗时更短的订单得分更高"""
    f1 = _features("C1", price=5000, distance_km=10.0)
    f2 = _features("C2", price=5000, distance_km=200.0)
    s1 = default_cargo_score(f1)
    s2 = default_cargo_score(f2)
    assert s1 > s2  # 空驶少 → 总耗时短 → 分更高


def test_default_score_penalty_deadhead():
    """空驶 < 50km 加 20 分"""
    f_short = _features("C_SHORT", price=5000, distance_km=30.0)
    f_long = _features("C_LONG", price=5000, distance_km=60.0)
    s_short = default_cargo_score(f_short)
    s_long = default_cargo_score(f_long)
    # 短空驶有 +20 加分
    assert s_short > s_long


def test_default_score_time_window_slack():
    """时间窗松弛度加分"""
    # 两者价格距离相同，但窗口不同
    item1 = _base_item("C1", price=5000, distance_km=30.0)
    item1["cargo"]["load_time"] = ["2026-03-02 08:00:00", "2026-03-02 20:00:00"]
    item2 = _base_item("C2", price=5000, distance_km=30.0)
    item2["cargo"]["load_time"] = ["2026-03-02 08:00:00", "2026-03-02 09:00:00"]
    f1 = CargoFeatures(item1, current_sim_minutes=1920, reposition_speed_kmh=60, cost_per_km=1.5)
    f2 = CargoFeatures(item2, current_sim_minutes=1920, reposition_speed_kmh=60, cost_per_km=1.5)
    s1 = default_cargo_score(f1)
    s2 = default_cargo_score(f2)
    assert s1 > s2  # 宽窗口得分更高
