"""货源特征构建器：计算评分和排序所需的基础特征。"""

from __future__ import annotations

import math
from datetime import datetime
from typing import Any


# 仿真纪元
_SIMULATION_EPOCH = datetime(2026, 3, 1, 0, 0, 0)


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


def _wall_time_to_minutes(wall_time: str) -> int:
    """墙钟时间转仿真分钟数"""
    dt = datetime.strptime(str(wall_time).strip(), "%Y-%m-%d %H:%M:%S")
    delta = dt - _SIMULATION_EPOCH
    return int(delta.total_seconds() // 60)


def _wall_time_to_hour(wall_time: str) -> int:
    """墙钟时间转小时数"""
    dt = datetime.strptime(str(wall_time).strip(), "%Y-%m-%d %H:%M:%S")
    return dt.hour


class CargoFeatures:
    """单个货源的特征集合"""

    def __init__(
        self,
        item: dict[str, Any],
        *,
        current_sim_minutes: int,
        reposition_speed_kmh: float,
        cost_per_km: float,
        simulation_horizon_minutes: int | None = None,
    ):
        self.item = item
        self.cargo = item.get("cargo", {})
        self.cargo_id = self.cargo.get("cargo_id", "")

        # 基础距离
        self.deadhead_km = float(item.get("distance_km", 0))
        start = self.cargo.get("start", {})
        end = self.cargo.get("end", {})
        self.start_lat = float(start.get("lat", 0))
        self.start_lng = float(start.get("lng", 0))
        self.end_lat = float(end.get("lat", 0))
        self.end_lng = float(end.get("lng", 0))
        self.haul_km = _haversine_km(self.start_lat, self.start_lng, self.end_lat, self.end_lng)

        # 价格（已归一化为元）
        self.price = float(self.cargo.get("price", 0))

        # 时间
        self.cost_time_minutes = int(self.cargo.get("cost_time_minutes", 0))
        self.deadhead_minutes = _distance_to_minutes(self.deadhead_km, reposition_speed_kmh)
        self.haul_minutes = _distance_to_minutes(self.haul_km, reposition_speed_kmh)

        # 装货时间窗
        self.window_start_minutes: int | None = None
        self.window_end_minutes: int | None = None
        self.window_start_hour: int | None = None
        self.window_end_hour: int | None = None
        self.wait_minutes = 0
        self.arrival_minutes = current_sim_minutes + self.deadhead_minutes
        self.load_time = self.cargo.get("load_time")
        if self.load_time and isinstance(self.load_time, (list, tuple)) and len(self.load_time) == 2:
            try:
                self.window_start_minutes = _wall_time_to_minutes(self.load_time[0])
                self.window_end_minutes = _wall_time_to_minutes(self.load_time[1])
                self.window_start_hour = _wall_time_to_hour(self.load_time[0])
                self.window_end_hour = _wall_time_to_hour(self.load_time[1])
                if self.arrival_minutes < self.window_start_minutes:
                    self.wait_minutes = self.window_start_minutes - self.arrival_minutes
            except (ValueError, TypeError):
                pass

        # 总耗时
        self.total_minutes = self.deadhead_minutes + self.wait_minutes + self.cost_time_minutes

        # 完成时刻
        self.finish_minutes = current_sim_minutes + self.total_minutes

        # 运费成本
        self.fuel_cost = (self.deadhead_km + self.haul_km) * cost_per_km

        # 利润
        self.gross_profit = self.price - self.fuel_cost

        # 利润密度（元/分钟）
        self.profit_per_minute = self.gross_profit / self.total_minutes if self.total_minutes > 0 else 0

        # 利润密度（元/公里）
        self.profit_per_km = self.gross_profit / (self.deadhead_km + self.haul_km) if (self.deadhead_km + self.haul_km) > 0 else 0

        # Horizon 检查
        self.within_horizon = True
        if simulation_horizon_minutes is not None:
            self.within_horizon = self.finish_minutes <= simulation_horizon_minutes

        # 货品名称
        self.cargo_name = self.cargo.get("cargo_name", "")

    def to_dict(self) -> dict[str, Any]:
        """转换为字典（用于 prompt 或日志）"""
        return {
            "cargo_id": self.cargo_id,
            "cargo_name": self.cargo_name,
            "price": self.price,
            "deadhead_km": round(self.deadhead_km, 2),
            "haul_km": round(self.haul_km, 2),
            "cost_time_minutes": self.cost_time_minutes,
            "deadhead_minutes": self.deadhead_minutes,
            "haul_minutes": self.haul_minutes,
            "wait_minutes": self.wait_minutes,
            "total_minutes": self.total_minutes,
            "finish_minutes": self.finish_minutes,
            "fuel_cost": round(self.fuel_cost, 2),
            "gross_profit": round(self.gross_profit, 2),
            "profit_per_minute": round(self.profit_per_minute, 2),
            "profit_per_km": round(self.profit_per_km, 2),
            "within_horizon": self.within_horizon,
            "load_time": self.cargo.get("load_time"),
            "start": self.cargo.get("start"),
            "end": self.cargo.get("end"),
        }

    def to_prompt_dict(self) -> dict[str, Any]:
        """转换为适合 prompt 的精简字典"""
        return {
            "cargo_id": self.cargo_id,
            "price": self.price,
            "cost_time_minutes": self.cost_time_minutes,
            "deadhead_km": round(self.deadhead_km, 2),
            "haul_km": round(self.haul_km, 2),
            "total_minutes": self.total_minutes,
            "profit": round(self.gross_profit, 2),
            "profit_per_minute": round(self.profit_per_minute, 2),
            "load_time": self.cargo.get("load_time"),
            "start": self.cargo.get("start"),
            "end": self.cargo.get("end"),
        }


def build_cargo_features(
    items: list[dict[str, Any]],
    *,
    current_sim_minutes: int,
    reposition_speed_kmh: float,
    cost_per_km: float,
    simulation_horizon_minutes: int | None = None,
) -> list[CargoFeatures]:
    """批量构建货源特征"""
    features = []
    for item in items:
        try:
            feat = CargoFeatures(
                item,
                current_sim_minutes=current_sim_minutes,
                reposition_speed_kmh=reposition_speed_kmh,
                cost_per_km=cost_per_km,
                simulation_horizon_minutes=simulation_horizon_minutes,
            )
            if feat.within_horizon:
                features.append(feat)
        except Exception:
            continue
    return features
