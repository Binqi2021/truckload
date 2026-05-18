"""test_preference_rules.py — L1 单规则测试：偏好解析与规则匹配"""

import sys
from pathlib import Path

# 确保 demo/ 在 sys.path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from agent.preference_rules import (
    DriverPreferences,
    ForbiddenCargoRule,
    TimeWindowRule,
    RestRequirementRule,
    DistanceLimitRule,
    GeographicConstraintRule,
    parse_driver_preferences,
    format_preference_summary,
)


def _make_pref(content: str, penalty: int = 100) -> dict:
    return {"content": content, "penalty_amount": penalty}


# ── parse_driver_preferences: 禁运品类 ──

def test_forbidden_cargo_strict():
    prefs = parse_driver_preferences([
        _make_pref("不接「化学品」货源品类"),
    ])
    assert len(prefs.forbidden_cargo) == 1
    rule = prefs.forbidden_cargo[0]
    assert rule.is_strict is True
    assert rule.matches("化学品运输")
    assert not rule.matches("电子产品")


def test_forbidden_cargo_multiple():
    prefs = parse_driver_preferences([
        _make_pref("不接「化学品或危化品」货源品类"),
    ])
    rule = prefs.forbidden_cargo[0]
    assert rule.matches("危化品")
    assert rule.matches("化学品")


def test_forbidden_cargo_loose():
    prefs = parse_driver_preferences([
        _make_pref("尽量不拉「生鲜」货源品类"),
    ])
    rule = prefs.forbidden_cargo[0]
    assert rule.is_strict is False
    assert rule.matches("生鲜冷链")
    assert not rule.matches("电子产品")


# ── 地理约束 ──

def test_geographic_avoid_zone():
    prefs = parse_driver_preferences([
        _make_pref("不得进入以（31.0,121.0）为圆心、半径50公里的禁区"),
    ])
    assert len(prefs.geographic) == 1
    rule = prefs.geographic[0]
    assert rule.constraint_type == "avoid_zone"
    assert rule.lat == 31.0
    assert rule.lng == 121.0
    assert rule.radius_km == 50.0


def test_geographic_stay_within():
    prefs = parse_driver_preferences([
        _make_pref("北纬31.0至32.0，东经121.0至122.0的范围内活动"),
    ])
    assert len(prefs.geographic) == 1
    rule = prefs.geographic[0]
    assert rule.constraint_type == "stay_within"
    assert rule.lat_min == 31.0
    assert rule.lat_max == 32.0
    assert rule.lng_min == 121.0
    assert rule.lng_max == 122.0


# ── 时间窗口 ──

def test_time_window_no_cross_midnight():
    prefs = parse_driver_preferences([
        _make_pref("8点至18点不接单赶路"),
    ])
    assert len(prefs.time_window) == 1
    tw = prefs.time_window[0]
    assert tw.hour_start == 8
    assert tw.hour_end == 18
    assert tw.is_active(10) is True
    assert tw.is_active(7) is False
    assert tw.is_active(18) is False  # end 是开区间


def test_time_window_cross_midnight():
    prefs = parse_driver_preferences([
        _make_pref("23点至次日6点不接单赶路"),
    ])
    tw = prefs.time_window[0]
    assert tw.hour_start == 23
    assert tw.hour_end == 6
    assert tw.is_active(0) is True
    assert tw.is_active(2) is True
    assert tw.is_active(23) is True
    assert tw.is_active(6) is False
    assert tw.is_active(12) is False


def test_time_window_midnight_prefix():
    """凌晨X点至Y点格式"""
    prefs = parse_driver_preferences([
        _make_pref("凌晨2点至6点不接单赶路"),
    ])
    tw = prefs.time_window[0]
    assert tw.hour_start == 2
    assert tw.hour_end == 6
    assert tw.is_active(3) is True
    assert tw.is_active(1) is False


# ── 休息要求 ──

def test_rest_requirement():
    prefs = parse_driver_preferences([
        _make_pref("停车休息至少8小时"),
    ])
    assert len(prefs.rest) == 1
    assert prefs.rest[0].min_rest_hours == 8
    assert prefs.rest[0].penalty_amount == 100


def test_rest_requirement_variants():
    """测试不同休息要求文本格式"""
    prefs = parse_driver_preferences([_make_pref("连续停车熄火休息满6小时")])
    assert len(prefs.rest) == 1
    assert prefs.rest[0].min_rest_hours == 6

    # "连着休息要至少10小时" 不匹配现有正则，落入 special
    prefs2 = parse_driver_preferences([_make_pref("连着休息要至少10小时")])
    assert len(prefs2.special) == 1


# ── 距离限制 ──

def test_haul_distance_limit():
    prefs = parse_driver_preferences([
        _make_pref("装货点至卸货点的干线距离不得超过500公里"),
    ])
    rule = prefs.distance[0]
    assert rule.limit_type == "haul_distance"
    assert rule.max_km == 500.0


def test_deadhead_distance_limit():
    prefs = parse_driver_preferences([
        _make_pref("空驶距离不得超过100公里"),
    ])
    rule = prefs.distance[0]
    assert rule.limit_type == "deadhead"
    assert rule.max_km == 100.0


# ── 每日接单上限 ──

def test_max_daily_orders():
    prefs = parse_driver_preferences([
        _make_pref("同一天接单不得超过3单"),
    ])
    assert prefs.max_daily_orders == 3


# ── 无法识别的规则 → special ──

def test_unrecognized_goes_to_special():
    prefs = parse_driver_preferences([
        _make_pref("这是一条无法识别的规则"),
    ])
    assert len(prefs.special) == 1
    assert prefs.forbidden_cargo == []
    assert prefs.geographic == []


# ── ForbiddenCargoRule.matches 子串匹配 ──

def test_forbidden_rule_matches_substring():
    rule = ForbiddenCargoRule(categories=("化学品",), penalty_amount=0)
    assert rule.matches("危险化学品运输")
    assert rule.matches("化学品")
    assert not rule.matches("电子产品")


# ── TimeWindowRule.is_active 边界 ──

def test_time_window_same_hour():
    """start == end: is_active 始终返回 True（跨午夜分支）"""
    tw = TimeWindowRule(hour_start=12, hour_end=12, rule_type="no_order_no_reposition", penalty_amount=0)
    assert tw.is_active(12) is True
    assert tw.is_active(0) is True


# ── GeographicConstraintRule ──

def test_stay_within_zone_inside():
    rule = GeographicConstraintRule(
        "stay_within", lat_min=30.0, lat_max=32.0, lng_min=120.0, lng_max=122.0
    )
    assert rule.is_point_in_zone(31.0, 121.0) is True
    assert rule.is_point_in_zone(33.0, 121.0) is False
    assert rule.is_cargo_end_in_zone(31.5, 121.5) is True
    assert rule.is_cargo_end_in_zone(33.0, 121.0) is False


def test_avoid_zone_inside():
    rule = GeographicConstraintRule("avoid_zone", lat=31.0, lng=121.0, radius_km=50)
    # 同一点应该在禁区内
    assert rule.is_point_in_zone(31.0, 121.0) is True


# ── format_preference_summary ──

def test_format_preference_summary():
    prefs = DriverPreferences(
        time_window=[TimeWindowRule(23, 6, "no_order_no_reposition", 100)],
        rest=[RestRequirementRule(8, 100)],
        max_daily_orders=3,
    )
    lines = format_preference_summary(prefs)
    text = "\n".join(lines)
    assert "不可操作时段" in text
    assert "休息" in text
    assert "每日接单上限" in text


def test_format_preference_summary_empty():
    prefs = DriverPreferences()
    assert format_preference_summary(prefs) == []


# ── 首单开工特殊规则 ──

def test_first_order_deadline_summary():
    prefs = parse_driver_preferences([
        _make_pref("当天若有接单，首单开工不得晚于当天8点"),
    ])
    lines = format_preference_summary(prefs)
    assert any("首单须在" in l for l in lines)


# ── 多规则同时解析 ──

def test_multiple_preferences():
    prefs = parse_driver_preferences([
        _make_pref("不接「化学品」货源品类"),
        _make_pref("空驶距离不得超过200公里"),
        _make_pref("同一天接单不得超过2单"),
    ])
    assert len(prefs.forbidden_cargo) == 1
    assert len(prefs.distance) == 1
    assert prefs.max_daily_orders == 2
