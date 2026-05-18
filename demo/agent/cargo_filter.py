"""
货源硬过滤器：根据司机偏好和货源属性过滤不可行货源。

过滤规则：
1. 车长匹配
2. 禁运品类
3. 装货时间窗可达
4. 干线距离限制
5. 空驶距离限制
6. 地理边界约束
7. horizon不超出
"""

from __future__ import annotations

import math
from datetime import datetime
from typing import Any

from .preference_rules import DriverPreferences, ForbiddenCargoRule


# 仿真纪元
_SIMULATION_EPOCH = datetime(2026, 3, 1, 0, 0, 0)


def _wall_time_to_minutes(wall_time: str) -> int:
    """墙钟时间转仿真分钟数"""
    dt = datetime.strptime(str(wall_time).strip(), "%Y-%m-%d %H:%M:%S")
    delta = dt - _SIMULATION_EPOCH
    return int(delta.total_seconds() // 60)


def _haversine_km(lat1: float, lng1: float, lat2: float, lng2: float) -> float:
    """球面距离"""
    R = 6371.0
    p1, l1, p2, l2 = map(math.radians, [lat1, lng1, lat2, lng2])
    dp, dl = p2 - p1, l2 - l1
    h = math.sin(dp / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2) ** 2
    return 2 * R * math.asin(math.sqrt(min(1.0, max(0.0, h))))


def _distance_to_minutes(distance_km: float, speed_km_per_hour: float) -> int:
    """距离转行驶分钟数"""
    if distance_km <= 0:
        return 0
    return max(1, math.ceil((distance_km / speed_km_per_hour) * 60))


class CargoFilterResult:
    """过滤结果"""
    def __init__(self, item: dict[str, Any], is_valid: bool, reason: str = ""):
        self.item = item
        self.is_valid = is_valid
        self.reason = reason


class CargoFilter:
    """货源硬过滤器"""

    def __init__(
        self,
        preferences: DriverPreferences,
        truck_length: str,
        reposition_speed_kmh: float = 60.0,
        simulation_horizon_minutes: int | None = None,
    ):
        self._prefs = preferences
        self._truck_length = truck_length
        self._speed = reposition_speed_kmh
        self._horizon = simulation_horizon_minutes

    def filter(
        self,
        items: list[dict[str, Any]],
        current_sim_minutes: int,
        current_lat: float,
        current_lng: float,
    ) -> list[dict[str, Any]]:
        """过滤货源，返回可行货源"""
        results: list[dict[str, Any]] = []
        for item in items:
            if self._check_item(item, current_sim_minutes, current_lat, current_lng):
                results.append(item)
        return results

    def _check_item(
        self,
        item: dict[str, Any],
        current_sim_minutes: int,
        current_lat: float,
        current_lng: float,
    ) -> bool:
        cargo = item.get("cargo", {})
        distance_km = float(item.get("distance_km", 0))

        # 1. 车长匹配
        if not self._check_truck_length(cargo):
            return False

        # 2. 禁运品类
        cargo_name = cargo.get("cargo_name", "")
        if self._is_forbidden_cargo(cargo_name):
            return False

        # 3. 装货时间窗可达
        if not self._check_time_window_reachable(
            cargo, current_sim_minutes, distance_km
        ):
            return False

        # 4. 干线距离限制
        if not self._check_haul_distance(cargo):
            return False

        # 5. 空驶距离限制
        if not self._check_deadhead_limit(distance_km):
            return False

        # 6. 地理边界约束
        if not self._check_geographic_bounds(cargo, current_lat, current_lng):
            return False

        # 7. horizon 检查
        if not self._check_horizon(cargo, current_sim_minutes, distance_km):
            return False

        return True

    def _check_truck_length(self, cargo: dict[str, Any]) -> bool:
        """车长匹配检查"""
        cargo_truck_lengths = cargo.get("truck_length", [])
        if not cargo_truck_lengths:
            return True
        if isinstance(cargo_truck_lengths, list):
            return self._truck_length in cargo_truck_lengths
        return True

    def _is_forbidden_cargo(self, cargo_name: str) -> bool:
        """禁运品类检查"""
        for rule in self._prefs.forbidden_cargo:
            if rule.matches(cargo_name):
                return True
        return False

    def _check_time_window_reachable(
        self,
        cargo: dict[str, Any],
        current_sim_minutes: int,
        distance_km: float,
    ) -> bool:
        """装货时间窗可达检查"""
        load_time = cargo.get("load_time")
        if not load_time or not isinstance(load_time, (list, tuple)) or len(load_time) != 2:
            return True

        try:
            window_end = _wall_time_to_minutes(load_time[1])
        except (ValueError, TypeError):
            return True

        deadhead_minutes = _distance_to_minutes(distance_km, self._speed)
        arrival_minutes = current_sim_minutes + deadhead_minutes

        return arrival_minutes <= window_end

    def _check_haul_distance(self, cargo: dict[str, Any]) -> bool:
        """干线距离限制检查"""
        start = cargo.get("start", {})
        end = cargo.get("end", {})
        try:
            start_lat = float(start.get("lat", 0))
            start_lng = float(start.get("lng", 0))
            end_lat = float(end.get("lat", 0))
            end_lng = float(end.get("lng", 0))
        except (TypeError, ValueError):
            return True

        haul_distance = _haversine_km(start_lat, start_lng, end_lat, end_lng)

        for rule in self._prefs.distance:
            if rule.limit_type == "haul_distance" and haul_distance > rule.max_km:
                return False
        return True

    def _check_deadhead_limit(self, distance_km: float) -> bool:
        """空驶距离限制检查"""
        for rule in self._prefs.distance:
            if rule.limit_type == "deadhead" and distance_km > rule.max_km:
                return False
        return True

    def _check_geographic_bounds(
        self,
        cargo: dict[str, Any],
        current_lat: float,
        current_lng: float,
    ) -> bool:
        """地理边界检查（仅 stay_within 类型）"""
        end = cargo.get("end", {})
        try:
            end_lat = float(end.get("lat", 0))
            end_lng = float(end.get("lng", 0))
        except (TypeError, ValueError):
            return True

        for rule in self._prefs.geographic:
            if rule.constraint_type != "stay_within":
                continue
            # 检查当前位置和卸货点是否都在活动范围内
            if not rule.is_cargo_end_in_zone(current_lat, current_lng):
                return False
            if not rule.is_cargo_end_in_zone(end_lat, end_lng):
                return False
        return True

    def _check_horizon(
        self,
        cargo: dict[str, Any],
        current_sim_minutes: int,
        distance_km: float,
    ) -> bool:
        """检查能否在 simulation_horizon 内完成"""
        if self._horizon is None:
            return True

        load_time = cargo.get("load_time")
        cost_time = cargo.get("cost_time_minutes", 0)

        try:
            cost_time = int(cost_time)
        except (ValueError, TypeError):
            cost_time = 0

        # 空驶时间
        deadhead_minutes = _distance_to_minutes(distance_km, self._speed)

        # 装货等待时间
        waiting_minutes = 0
        if load_time and isinstance(load_time, (list, tuple)) and len(load_time) == 2:
            try:
                window_start = _wall_time_to_minutes(load_time[0])
                window_end = _wall_time_to_minutes(load_time[1])
                arrival_minutes = current_sim_minutes + deadhead_minutes
                if arrival_minutes < window_start:
                    waiting_minutes = window_start - arrival_minutes
            except (ValueError, TypeError):
                pass

        # 完成时间 = 空驶 + 等待 + 装运卸
        finish_minutes = current_sim_minutes + deadhead_minutes + waiting_minutes + cost_time

        return finish_minutes <= self._horizon
