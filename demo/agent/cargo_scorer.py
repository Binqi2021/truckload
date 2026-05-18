"""
货源评分器：为可行货源打分，支持排序。
"""

from __future__ import annotations

import math
from typing import Any

from .cargo_feature_builder import CargoFeatures


def default_cargo_score(features: CargoFeatures, **kwargs: Any) -> float:
    """默认评分函数：综合利润密度、空驶距离、时间窗松弛度"""
    score = features.profit_per_minute * 100  # 基础利润密度加权

    # 负向加权大空驶
    if features.deadhead_km < 50:
        score += 20
    elif features.deadhead_km < 100:
        score += 10
    else:
        score -= features.deadhead_km * 0.1

    # 时间窗松弛度加分
    if features.window_start_minutes is not None and features.window_end_minutes is not None:
        window_slack = features.window_end_minutes - features.arrival_minutes
        if window_slack > 60:  # 超过1小时松弛
            score += 10
        elif window_slack < 0:
            score -= 100  # 已经超时禁止
        else:
            score += max(0, window_slack / 60)

    # 等待时间惩罚（越少等待越好）
    if features.wait_minutes > 0:
        score -= features.wait_minutes * 0.05

    # 总耗时惩罚（越快完成越好）
    if features.total_minutes > 0:
        score += 500 / features.total_minutes  # 短单加分

    return score


class CargoScorer:
    """货源评分排序器"""

    def __init__(self, score_func: Any = default_cargo_score):
        self._score_func = score_func

    def score_and_rank(
        self,
        features_list: list[CargoFeatures],
        top_k: int = 20,
    ) -> list[tuple[float, CargoFeatures]]:
        """
        为每个货源打分并排序
        返回: [(score, features), ...] 按分数降序
        """
        scored: list[tuple[float, CargoFeatures]] = []
        for features in features_list:
            try:
                score = self._score_func(features)
                scored.append((score, features))
            except Exception:
                continue

        # 按分数降序排序
        scored.sort(key=lambda x: x[0], reverse=True)

        return scored[:top_k]

    def select_best(
        self,
        features_list: list[CargoFeatures],
    ) -> CargoFeatures | None:
        """选择分数最高的货源"""
        if not features_list:
            return None
        ranked = self.score_and_rank(features_list, top_k=1)
        return ranked[0][1] if ranked else None


def profit_density_score(features: CargoFeatures, **kwargs: Any) -> float:
    """纯利润密度评分（元/分钟）"""
    return features.profit_per_minute


def profit_efficiency_score(features: CargoFeatures, **kwargs: Any) -> float:
    """利润效率评分（考虑空驶成本）"""
    if features.haul_km <= 0:
        return -float('inf')
    # 使用平均每公里收益
    return features.gross_profit / (features.deadhead_km + features.haul_km)


def urgent_priority_score(
    features: CargoFeatures,
    *,
    time_pressure_threshold: int = 120,  # 2小时
    **kwargs: Any,
) -> float:
    """紧急优先评分（时间窗紧了的货）"""
    base = features.profit_per_minute

    # 检查是否时间紧张
    if features.window_end_minutes is not None:
        remaining = features.window_end_minutes - features.arrival_minutes
        if remaining < time_pressure_threshold:
            # 时间紧张的货加强
            base *= (1 + (time_pressure_threshold - remaining) / time_pressure_threshold)

    return base
