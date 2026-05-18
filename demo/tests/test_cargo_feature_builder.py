"""test_cargo_feature_builder.py — L1 单规则测试：特征计算"""

import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from agent.cargo_feature_builder import CargoFeatures, build_cargo_features, _haversine_km


def _base_item(**overrides) -> dict:
    item = {
        "cargo": {
            "cargo_id": "C001",
            "cargo_name": "电子产品",
            "start": {"lat": 31.0, "lng": 121.0},
            "end": {"lat": 32.0, "lng": 122.0},
            "load_time": [
                "2026-03-02 08:00:00",
                "2026-03-02 20:00:00",
            ],
            "cost_time_minutes": 120,
            "price": 5000,
        },
        "distance_km": 60.0,
    }
    for k, v in overrides.items():
        if k.startswith("cargo_"):
            item["cargo"][k.replace("cargo_", "")] = v
        else:
            item[k] = v
    return item


def _build(item, sim_minutes=1920, speed=60.0, cost_per_km=1.5, horizon=None) -> CargoFeatures:
    feat = CargoFeatures(
        item,
        current_sim_minutes=sim_minutes,
        reposition_speed_kmh=speed,
        cost_per_km=cost_per_km,
        simulation_horizon_minutes=horizon,
    )
    return feat


# ── haversine ──

def test_haversine_same_point():
    assert _haversine_km(31.0, 121.0, 31.0, 121.0) == 0.0


def test_haversine_shanghai_to_nanjing():
    """上海(31.23,121.47) → 南京(32.06,118.80) ≈ 270-310km"""
    dist = _haversine_km(31.23, 121.47, 32.06, 118.80)
    assert 250 < dist < 330


def test_haversine_symmetry():
    d1 = _haversine_km(31.0, 121.0, 32.0, 122.0)
    d2 = _haversine_km(32.0, 122.0, 31.0, 121.0)
    assert abs(d1 - d2) < 0.01


# ── 距离与时间 ──

def test_deadhead_minutes():
    """60km @ 60km/h = 60min"""
    feat = _base_item()
    f = _build(feat)
    assert f.deadhead_km == 60.0
    assert f.deadhead_minutes == 60


def test_haul_minutes():
    """haul_km ≈ 146km @ 60km/h → 147min (ceil)"""
    f = _build(_base_item())
    assert f.haul_km > 140
    assert f.haul_minutes == math.ceil((f.haul_km / 60.0) * 60)


# ── 成本与利润 ──

def test_fuel_cost():
    f = _build(_base_item())
    expected = (f.deadhead_km + f.haul_km) * 1.5
    assert abs(f.fuel_cost - expected) < 0.01


def test_gross_profit():
    f = _build(_base_item())
    expected = 5000 - f.fuel_cost
    assert abs(f.gross_profit - expected) < 0.01


def test_profit_per_minute():
    f = _build(_base_item())
    expected = f.gross_profit / f.total_minutes
    assert abs(f.profit_per_minute - expected) < 0.01


def test_profit_per_km():
    f = _build(_base_item())
    total_km = f.deadhead_km + f.haul_km
    expected = f.gross_profit / total_km
    assert abs(f.profit_per_km - expected) < 0.01


# ── 时间窗与等待 ──

def test_wait_when_early():
    """到达早于窗口开始 → 有等待时间"""
    # sim_minutes=1800, deadhead=60min → arrival=1860
    # 窗口开始=1920(08:00) → wait=60min
    f = _build(_base_item(), sim_minutes=1800)
    assert f.wait_minutes == 60


def test_no_wait_when_onschedule():
    """到达在窗口内 → 无等待"""
    # sim_minutes=1920, arrival=1980, 窗口1920-2640
    f = _build(_base_item(), sim_minutes=1920)
    assert f.wait_minutes == 0


def test_no_wait_when_no_load_time():
    item = _base_item(cargo_load_time=None)
    f = _build(item)
    assert f.wait_minutes == 0


# ── total_minutes & finish_minutes ──

def test_total_minutes():
    f = _build(_base_item(), sim_minutes=1920)
    expected = f.deadhead_minutes + f.wait_minutes + f.cost_time_minutes
    assert f.total_minutes == expected


def test_finish_minutes():
    f = _build(_base_item(), sim_minutes=1920)
    assert f.finish_minutes == 1920 + f.total_minutes


# ── within_horizon ──

def test_within_horizon_true():
    f = _build(_base_item(), sim_minutes=1920, horizon=5000)
    assert f.within_horizon is True


def test_within_horizon_false():
    f = _build(_base_item(), sim_minutes=1920, horizon=100)
    assert f.within_horizon is False


def test_no_horizon():
    f = _build(_base_item(), sim_minutes=1920, horizon=None)
    assert f.within_horizon is True


# ── to_prompt_dict ──

def test_to_prompt_dict_keys():
    f = _build(_base_item())
    d = f.to_prompt_dict()
    for key in ("cargo_id", "price", "cost_time_minutes", "deadhead_km",
                "haul_km", "total_minutes", "profit", "profit_per_minute",
                "load_time", "start", "end"):
        assert key in d, f"Missing key: {key}"
    assert d["profit"] == round(f.gross_profit, 2)


# ── build_cargo_features 批量 ──

def test_build_empty_list():
    result = build_cargo_features([], current_sim_minutes=0, reposition_speed_kmh=60, cost_per_km=1.5)
    assert result == []


def test_build_skips_bad_items():
    """异常 item 被跳过，不抛异常"""
    good = _base_item()
    bad = {"cargo": None}
    result = build_cargo_features(
        [good, bad],
        current_sim_minutes=1920,
        reposition_speed_kmh=60,
        cost_per_km=1.5,
    )
    assert len(result) == 1
    assert result[0].cargo_id == "C001"


def test_build_filters_out_of_horizon():
    """finish > horizon 的 item 被过滤"""
    item = _base_item()
    result = build_cargo_features(
        [item],
        current_sim_minutes=1920,
        reposition_speed_kmh=60,
        cost_per_km=1.5,
        simulation_horizon_minutes=100,
    )
    assert len(result) == 0
