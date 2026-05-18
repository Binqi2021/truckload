"""test_cargo_filter.py — L1 单规则测试：货源硬过滤器"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from agent.cargo_filter import CargoFilter
from agent.preference_rules import (
    DriverPreferences,
    ForbiddenCargoRule,
    DistanceLimitRule,
    GeographicConstraintRule,
)


def _base_item(**overrides) -> dict:
    """构造一个全部通过的基础 item"""
    item = {
        "cargo": {
            "cargo_id": "C001",
            "cargo_name": "电子产品",
            "truck_length": ["9.6m"],
            "start": {"lat": 31.0, "lng": 121.0},
            "end": {"lat": 32.0, "lng": 122.0},
            "load_time": [
                "2026-03-02 08:00:00",
                "2026-03-02 20:00:00",
            ],
            "cost_time_minutes": 120,
            "price": 5000,
        },
        "distance_km": 30.0,
    }
    for k, v in overrides.items():
        if k.startswith("cargo_"):
            item["cargo"][k.replace("cargo_", "")] = v
        else:
            item[k] = v
    return item


def _make_filter(
    prefs: DriverPreferences | None = None,
    truck_length: str = "9.6m",
    horizon: int | None = None,
) -> CargoFilter:
    if prefs is None:
        prefs = DriverPreferences()
    return CargoFilter(
        preferences=prefs,
        truck_length=truck_length,
        reposition_speed_kmh=60.0,
        simulation_horizon_minutes=horizon,
    )


def _filter_one(f: CargoFilter, item: dict, sim_minutes: int = 60 * 24) -> list:
    return f.filter([item], current_sim_minutes=sim_minutes, current_lat=31.0, current_lng=121.0)


# ── 全通过 ──

def test_base_item_passes():
    f = _make_filter()
    result = _filter_one(f, _base_item())
    assert len(result) == 1


def test_empty_cargo_truck_length_passes():
    """cargo.truck_length 为空列表 → 不限制"""
    f = _make_filter(truck_length="9.6m")
    item = _base_item(cargo_truck_length=[])
    result = _filter_one(f, item)
    assert len(result) == 1


# ── 车长不匹配 ──

def test_truck_length_mismatch():
    f = _make_filter(truck_length="9.6m")
    item = _base_item(cargo_truck_length=["4.2m"])
    result = _filter_one(f, item)
    assert len(result) == 0


def test_truck_length_match():
    f = _make_filter(truck_length="9.6m")
    item = _base_item(cargo_truck_length=["4.2m", "9.6m"])
    result = _filter_one(f, item)
    assert len(result) == 1


# ── 禁运品类 ──

def test_forbidden_cargo_filtered():
    prefs = DriverPreferences(
        forbidden_cargo=[ForbiddenCargoRule(("电子产品",), penalty_amount=100)]
    )
    f = _make_filter(prefs=prefs)
    result = _filter_one(f, _base_item())
    assert len(result) == 0


def test_non_forbidden_cargo_passes():
    prefs = DriverPreferences(
        forbidden_cargo=[ForbiddenCargoRule(("化学品",), penalty_amount=100)]
    )
    f = _make_filter(prefs=prefs)
    result = _filter_one(f, _base_item())
    assert len(result) == 1


# ── 时间窗可达 ──

def test_time_window_reachable():
    """到达时间在窗口内 → 通过"""
    f = _make_filter()
    # 30km @ 60km/h = 30min, sim_minutes=1440(次日0点), load_time 8-20点
    # 但 sim_minutes 是相对于 epoch 的分钟数，load_time 也是
    # 2026-03-02 08:00:00 = 1440+480=1920 分钟
    # 2026-03-02 20:00:00 = 1440+1200=2640 分钟
    # 到达 = 1920 + 30 = 1950 < 2640 → 可达
    result = _filter_one(f, _base_item(), sim_minutes=1920)
    assert len(result) == 1


def test_time_window_not_reachable():
    """到达时间超过窗口末 → 过滤"""
    f = _make_filter()
    # sim_minutes=2640, 到达=2640+30=2670 > 2640(窗口末)
    result = _filter_one(f, _base_item(), sim_minutes=2640)
    assert len(result) == 0


def test_no_load_time_passes():
    """无 load_time → 不检查时间窗"""
    f = _make_filter()
    item = _base_item()
    item["cargo"]["load_time"] = None
    result = _filter_one(f, item)
    assert len(result) == 1


# ── 干线距离限制 ──

def test_haul_distance_exceeded():
    prefs = DriverPreferences(
        distance=[DistanceLimitRule("haul_distance", max_km=100, penalty_amount=100)]
    )
    f = _make_filter(prefs=prefs)
    # haul_km = haversine(31,121 → 32,122) ≈ 157km > 100
    result = _filter_one(f, _base_item())
    assert len(result) == 0


def test_haul_distance_within_limit():
    prefs = DriverPreferences(
        distance=[DistanceLimitRule("haul_distance", max_km=200, penalty_amount=100)]
    )
    f = _make_filter(prefs=prefs)
    result = _filter_one(f, _base_item())
    assert len(result) == 1


# ── 空驶距离限制 ──

def test_deadhead_exceeded():
    prefs = DriverPreferences(
        distance=[DistanceLimitRule("deadhead", max_km=10, penalty_amount=100)]
    )
    f = _make_filter(prefs=prefs)
    item = _base_item(distance_km=50.0)
    result = _filter_one(f, item)
    assert len(result) == 0


def test_deadhead_within_limit():
    prefs = DriverPreferences(
        distance=[DistanceLimitRule("deadhead", max_km=100, penalty_amount=100)]
    )
    f = _make_filter(prefs=prefs)
    result = _filter_one(f, _base_item())
    assert len(result) == 1


# ── 地理边界 ──

def test_geographic_out_of_bounds():
    prefs = DriverPreferences(
        geographic=[GeographicConstraintRule(
            "stay_within", lat_min=30.0, lat_max=32.0, lng_min=120.0, lng_max=122.0
        )]
    )
    f = _make_filter(prefs=prefs)
    # end 坐标 (33,123) 超出范围
    item = _base_item()
    item["cargo"]["end"] = {"lat": 33.0, "lng": 123.0}
    result = _filter_one(f, item)
    assert len(result) == 0


def test_geographic_within_bounds():
    prefs = DriverPreferences(
        geographic=[GeographicConstraintRule(
            "stay_within", lat_min=30.0, lat_max=34.0, lng_min=120.0, lng_max=124.0
        )]
    )
    f = _make_filter(prefs=prefs)
    result = _filter_one(f, _base_item())
    assert len(result) == 1


# ── horizon ──

def test_horizon_exceeded():
    """完成时间 > horizon → 过滤"""
    # deadhead=30min, wait=0, cost=120min → total=150min
    # sim_minutes=1920, finish=2070 > horizon=2000
    f = _make_filter(horizon=2000)
    result = _filter_one(f, _base_item(), sim_minutes=1920)
    assert len(result) == 0


def test_horizon_within():
    f = _make_filter(horizon=3000)
    result = _filter_one(f, _base_item(), sim_minutes=1920)
    assert len(result) == 1


def test_no_horizon():
    """horizon=None → 不检查"""
    f = _make_filter(horizon=None)
    result = _filter_one(f, _base_item(), sim_minutes=1920)
    assert len(result) == 1


# ── 批量过滤 ──

def test_filter_multiple_items():
    f = _make_filter()
    good = _base_item()
    bad = _base_item(cargo_truck_length=["4.2m"])
    result = f.filter([good, bad], current_sim_minutes=1920, current_lat=31.0, current_lng=121.0)
    assert len(result) == 1
    assert result[0]["cargo"]["cargo_id"] == "C001"
