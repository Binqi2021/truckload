"""司机偏好规则解析器：将自然语言偏好转换为可执行的结构化规则。"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass, field
from typing import Any


@dataclass(frozen=True)
class ForbiddenCargoRule:
    """禁运品类规则"""
    categories: tuple[str, ...]
    penalty_amount: int
    is_strict: bool = True  # True=禁运, False=尽量避免

    def matches(self, cargo_name: str) -> bool:
        for cat in self.categories:
            if cat in cargo_name or cargo_name in cat:
                return True
        return False


@dataclass(frozen=True)
class GeographicConstraintRule:
    """地理约束规则"""
    constraint_type: str  # "stay_within" | "avoid_zone" | "visit_point"
    lat: float = 0.0
    lng: float = 0.0
    radius_km: float = 0.0
    lat_min: float = 0.0
    lat_max: float = 0.0
    lng_min: float = 0.0
    lng_max: float = 0.0
    penalty_amount: int = 0

    def is_point_in_zone(self, lat: float, lng: float) -> bool:
        if self.constraint_type == "stay_within":
            return self.lat_min <= lat <= self.lat_max and self.lng_min <= lng <= self.lng_max
        elif self.constraint_type == "avoid_zone":
            dist = self._haversine_km(lat, lng, self.lat, self.lng)
            return dist <= self.radius_km
        return False

    def is_cargo_end_in_zone(self, end_lat: float, end_lng: float) -> bool:
        if self.constraint_type == "stay_within":
            return self.lat_min <= end_lat <= self.lat_max and self.lng_min <= end_lng <= self.lng_max
        return True

    @staticmethod
    def _haversine_km(lat1: float, lng1: float, lat2: float, lng2: float) -> float:
        R = 6371.0
        p1, l1, p2, l2 = map(math.radians, [lat1, lng1, lat2, lng2])
        dp, dl = p2 - p1, l2 - l1
        h = math.sin(dp / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2) ** 2
        return 2 * R * math.asin(math.sqrt(min(1.0, max(0.0, h))))


@dataclass(frozen=True)
class TimeWindowRule:
    """时间窗口规则（不可操作时段）"""
    hour_start: int
    hour_end: int
    rule_type: str  # "no_order_no_reposition" | "first_order_before"
    penalty_amount: int
    description: str = ""

    def is_active(self, wall_hour: int) -> bool:
        if self.rule_type == "first_order_before":
            return False  # 不是阻止，而是要求
        if self.hour_start < self.hour_end:
            return self.hour_start <= wall_hour < self.hour_end
        else:  # 跨午夜，如 23-6
            return wall_hour >= self.hour_start or wall_hour < self.hour_end


@dataclass(frozen=True)
class RestRequirementRule:
    """休息要求规则"""
    min_rest_hours: int
    penalty_amount: int
    description: str = ""


@dataclass(frozen=True)
class DistanceLimitRule:
    """距离限制规则"""
    limit_type: str  # "haul_distance" | "deadhead"
    max_km: float
    penalty_amount: int
    description: str = ""


@dataclass
class DriverPreferences:
    """解析后的司机偏好集合"""
    forbidden_cargo: list[ForbiddenCargoRule] = field(default_factory=list)
    geographic: list[GeographicConstraintRule] = field(default_factory=list)
    time_window: list[TimeWindowRule] = field(default_factory=list)
    rest: list[RestRequirementRule] = field(default_factory=list)
    distance: list[DistanceLimitRule] = field(default_factory=list)
    special: list[dict[str, Any]] = field(default_factory=list)
    max_daily_orders: int | None = None


def parse_driver_preferences(preferences: list[dict[str, Any]]) -> DriverPreferences:
    """解析司机偏好列表为结构化规则"""
    result = DriverPreferences()
    for pref in preferences:
        content = pref.get("content", "")
        penalty = pref.get("penalty_amount", 0) or 0
        if not content:
            continue
        _parse_single_preference(content, penalty, pref, result)
    return result


def _parse_single_preference(content: str, penalty: int, _raw: dict, result: DriverPreferences) -> None:
    # 禁运品类
    if "不接" in content and "货源品类" in content:
        categories = _extract_categories(content)
        if categories:
            result.forbidden_cargo.append(ForbiddenCargoRule(tuple(categories), penalty))
        return
    if "尽量不拉" in content and "货源品类" in content:
        categories = _extract_categories(content)
        if categories:
            result.forbidden_cargo.append(ForbiddenCargoRule(tuple(categories), penalty, is_strict=False))
        return
    # 地理约束 - 禁区
    m = re.search(r"不得进入以（(\d+\.?\d*)[，,](\d+\.?\d*)）为圆心、半径(\d+)公里", content)
    if m:
        result.geographic.append(GeographicConstraintRule(
            "avoid_zone", float(m.group(1)), float(m.group(2)), float(m.group(3)),
            penalty_amount=penalty
        ))
        return
    # 地理约束 - 活动范围
    m = re.search(r"北纬(\d+\.?\d+)至(\d+\.?\d+).*东经(\d+\.?\d+)至(\d+\.?\d+)", content)
    if m:
        result.geographic.append(GeographicConstraintRule(
            "stay_within",
            lat_min=float(m.group(1)), lat_max=float(m.group(2)),
            lng_min=float(m.group(3)), lng_max=float(m.group(4)),
            penalty_amount=penalty
        ))
        return
    # 时间窗口 - 禁止接单赶路
    m = re.search(r"(\d+)点(?:至|到)(?:次日)?(\d+)点.*不接单", content)
    if m:
        h1, h2 = int(m.group(1)), int(m.group(2))
        result.time_window.append(TimeWindowRule(h1, h2, "no_order_no_reposition", penalty, content))
        return
    m = re.search(r"凌晨(\d+)点至(\d+)点.*不接单", content)
    if m:
        result.time_window.append(TimeWindowRule(int(m.group(1)), int(m.group(2)), "no_order_no_reposition", penalty, content))
        return
    # 休息要求
    m = re.search(r"(?:连续|连着)?停车(?:熄火)?休息[满要至少]*(\d+)小时", content)
    if m:
        result.rest.append(RestRequirementRule(int(m.group(1)), penalty, content))
        return
    # 距离限制 - 干线
    m = re.search(r"装货点至卸货点.*?不得超过(\d+)公里", content)
    if m:
        result.distance.append(DistanceLimitRule("haul_distance", float(m.group(1)), penalty, content))
        return
    # 距离限制 - 空驶
    m = re.search(r"空驶.*?不得超过(\d+)公里", content)
    if m:
        result.distance.append(DistanceLimitRule("deadhead", float(m.group(1)), penalty, content))
        return
    # 每日接单上限
    m = re.search(r"同一天接单不得超过(\d+)单", content)
    if m:
        result.max_daily_orders = int(m.group(1))
        return
    # 特殊/复杂规则
    result.special.append({"content": content, "penalty_amount": penalty})


def _extract_categories(content: str) -> list[str]:
    """从偏好描述中提取禁运品类列表"""
    categories = []
    m = re.search(r"「(.+?)」", content)
    if m:
        raw = m.group(1)
        categories = re.split(r"或|、|,|/", raw)
        categories = [c.strip() for c in categories if c.strip()]
    return categories


def format_preference_summary(prefs: DriverPreferences) -> list[str]:
    """生成影响策略选择的偏好摘要（已由硬过滤覆盖的规则不再重复）。"""
    lines: list[str] = []

    for rule in prefs.time_window:
        if rule.hour_start < rule.hour_end:
            lines.append(f"不可操作时段: {rule.hour_start}:00-{rule.hour_end}:00（不接单、不空车赶路）")
        else:
            lines.append(f"不可操作时段: {rule.hour_start}:00-次日{rule.hour_end}:00（不接单、不空车赶路）")

    for rule in prefs.rest:
        lines.append(f"休息要求: 每天须连续停车休息至少{rule.min_rest_hours}小时")

    if prefs.max_daily_orders is not None:
        lines.append(f"每日接单上限: {prefs.max_daily_orders}单")

    for rule in prefs.special:
        content = rule.get("content", "")
        if not content:
            continue
        # 只保留影响决策策略的特殊规则摘要
        if "首单开工不得晚于" in content:
            m = re.search(r"首单开工不得晚于当天(\d+)点", content)
            if m:
                lines.append(f"当天若有接单，首单须在{m.group(1)}:00前开工")
        elif "至少要有" in content and ("整天不接单" in content or "整天既不接单" in content):
            m = re.search(r"至少要有(\d+)个", content)
            if m:
                lines.append(f"月度要求: 至少{m.group(1)}个整天不接单")
        elif "放空一整天" in content:
            m = re.search(r"至少放空(\d+)天", content)
            if m:
                lines.append(f"月度要求: 至少{m.group(1)}整天不接单")

    return lines
