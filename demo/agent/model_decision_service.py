"""模型决策服务：依赖 `simkit.ports.SimulationApiPort`，由评测进程注入具体环境。"""

from __future__ import annotations

import json
import logging
from typing import Any

from .cargo_feature_builder import build_cargo_features
from .cargo_filter import CargoFilter
from .cargo_scorer import CargoScorer
from .preference_rules import format_preference_summary, parse_driver_preferences
from simkit.ports import SimulationApiPort


class ModelDecisionService:
    """基于大模型的单步决策：拉取状态与候选货源，请求补全并解析为结构化动作。"""

    def __init__(self, api: SimulationApiPort) -> None:
        self._api = api
        self._logger = logging.getLogger("agent.decision_service")

    def decide(self, driver_id: str) -> dict[str, Any]:
        status = self._api.get_driver_status(driver_id)
        lat = float(status["current_lat"])
        lng = float(status["current_lng"])
        sim_minutes_before = int(status.get("simulation_progress_minutes", 0))

        cargo_resp = self._api.query_cargo(driver_id=driver_id, latitude=lat, longitude=lng)
        items = cargo_resp.get("items", [])

        status = self._api.get_driver_status(driver_id)
        current_sim_minutes = int(status.get("simulation_progress_minutes", 0))
        query_elapsed_minutes = current_sim_minutes - sim_minutes_before
        wall_time = status.get("simulation_wall_time", "")

        # 1. 硬过滤不可行货源
        truck_length = status.get("truck_length", "")
        cost_per_km = float(status.get("cost_per_km", 1.5))
        preferences = parse_driver_preferences(status.get("preferences", []))

        cargo_filter = CargoFilter(
            preferences=preferences,
            truck_length=truck_length,
            reposition_speed_kmh=60.0,
            simulation_horizon_minutes=None,
        )
        filtered_items = cargo_filter.filter(
            items,
            current_sim_minutes=current_sim_minutes,
            current_lat=lat,
            current_lng=lng,
        )

        # 2. 构建特征并评分
        features = build_cargo_features(
            filtered_items,
            current_sim_minutes=current_sim_minutes,
            reposition_speed_kmh=60.0,
            cost_per_km=cost_per_km,
        )

        scorer = CargoScorer()
        ranked = scorer.score_and_rank(features, top_k=20)

        self._logger.info(
            "decision input driver_id=%s time_min=%s elapsed_min=%s loc=(%.5f,%.5f) "
            "raw=%d filtered=%d ranked=%d",
            driver_id,
            current_sim_minutes,
            query_elapsed_minutes,
            lat,
            lng,
            len(items),
            len(filtered_items),
            len(ranked),
        )

        # 3. 构建 prompt 并调用模型
        preference_summary = format_preference_summary(preferences)
        prompt = self._build_prompt(
            driver_id=driver_id,
            status=status,
            wall_time=wall_time,
            query_elapsed_minutes=query_elapsed_minutes,
            raw_count=len(items),
            filtered_count=len(filtered_items),
            ranked_items=ranked,
            preference_summary=preference_summary,
        )
        model_resp = self._api.model_chat_completion(
            {
                "messages": [
                    {
                        "role": "system",
                        "content": (
                            "你是货运调度决策器。"
                            "只允许输出一个JSON对象，格式必须是"
                            '{"action":"take_order|reposition|wait","params":{...}}。'
                            "禁止输出markdown、解释或额外文本。"
                            "当action是take_order时，params必须包含cargo_id字符串；"
                            "当action是reposition时，params必须包含latitude和longitude数值；"
                            "当action是wait时，params必须包含duration_minutes正整数。"
                            "take_order的cargo_id只能从下方cargo_candidates列表中选择，"
                            "禁止使用列表中不存在的cargo_id。"
                            "driver_constraints 为该司机的特殊约束（不可操作时段、休息要求、每日上限等），"
                            "决策时必须遵守。若处于不可操作时段，应wait到该时段结束。"
                            "若当天已达接单上限，应wait到次日。若需休息，wait足够时长。"
                        ),
                    },
                    {"role": "user", "content": prompt},
                ],
                "response_format": {"type": "json_object"},
            }
        )
        action = self._parse_action(model_resp)
        self._logger.info(
            "decision output driver_id=%s action=%s params=%s",
            driver_id,
            action.get("action"),
            action.get("params"),
        )
        return action

    def _build_prompt(
        self,
        driver_id: str,
        status: dict[str, Any],
        wall_time: str,
        query_elapsed_minutes: int,
        raw_count: int,
        filtered_count: int,
        ranked_items: list[tuple[float, Any]],
        preference_summary: list[str],
    ) -> str:
        cargo_candidates = []
        for _, features in ranked_items[:20]:
            cargo_candidates.append(features.to_prompt_dict())

        decision_context: dict[str, Any] = {
            "decision_time": wall_time,
            "simulation_progress_minutes": status.get("simulation_progress_minutes"),
            "query_elapsed_minutes": query_elapsed_minutes,
            "driver_id": driver_id,
            "driver_status": {
                "current_lat": status.get("current_lat"),
                "current_lng": status.get("current_lng"),
                "truck_length": status.get("truck_length"),
                "completed_order_count": status.get("completed_order_count"),
            },
            "cargo_candidates": cargo_candidates,
            "note": (
                f"以上 {len(cargo_candidates)} 条候选货源已通过全部硬过滤"
                f"（共扫描 {raw_count} 条，通过 {filtered_count} 条）。"
                "你可以从中选择一条接单（take_order），也可以选择等待（wait）或调车（reposition）。"
                "take_order 时 cargo_id 必须是上述列表中的值。"
            ),
        }
        if preference_summary:
            decision_context["driver_constraints"] = preference_summary
        return json.dumps(decision_context, ensure_ascii=False)

    def _parse_action(self, model_resp: dict[str, Any]) -> dict[str, Any]:
        choices = model_resp.get("choices")
        if not isinstance(choices, list) or not choices:
            raise ValueError("模型返回缺少 choices")
        message = choices[0].get("message", {})
        content = message.get("content")
        if not isinstance(content, str) or not content.strip():
            raise ValueError("模型返回 content 为空")
        action = json.loads(content)
        if not isinstance(action, dict):
            raise ValueError("模型返回动作不是JSON对象")
        action_name = str(action.get("action", "")).strip().lower()
        params = action.get("params")
        if action_name not in {"take_order", "reposition", "wait"}:
            raise ValueError(f"模型返回未知action: {action_name}")
        if not isinstance(params, dict):
            raise ValueError("模型返回 params 必须是对象")
        if action_name == "take_order":
            cargo_id = str(params.get("cargo_id", "")).strip()
            if not cargo_id:
                raise ValueError("take_order 缺少有效 cargo_id")
            return {"action": "take_order", "params": {"cargo_id": cargo_id}}
        if action_name == "reposition":
            latitude = float(params["latitude"])
            longitude = float(params["longitude"])
            return {"action": "reposition", "params": {"latitude": latitude, "longitude": longitude}}
        duration_minutes = int(params["duration_minutes"])
        if duration_minutes <= 0:
            raise ValueError("wait.duration_minutes 必须为正整数")
        return {"action": "wait", "params": {"duration_minutes": duration_minutes}}
