"""test_decision_scenario.py — L2 固定案例回放：端到端决策链路场景测试"""

import json
from typing import Any

from agent.model_decision_service import ModelDecisionService
from simkit.ports import SimulationApiPort


# ──────────────────────────────────────────────────────
# FakeSimulationApi
# ──────────────────────────────────────────────────────

class FakeSimulationApi(SimulationApiPort):
    """可配置的 mock，实现 SimulationApiPort 协议。"""

    def __init__(
        self,
        driver_status: dict[str, Any] | None = None,
        driver_status_sequence: list[dict[str, Any]] | None = None,
        cargo_items: list[dict[str, Any]] | None = None,
        llm_action: dict[str, Any] | None = None,
    ):
        self._driver_status = driver_status or _base_driver_status()
        self._driver_status_seq = iter(driver_status_sequence) if driver_status_sequence else None
        self._cargo_items = cargo_items or []
        self._llm_action = llm_action or {"action": "wait", "params": {"duration_minutes": 60}}
        # 记录调用参数
        self.captured_payloads: list[dict[str, Any]] = []
        self.query_cargo_calls: list[dict[str, Any]] = []

    def get_driver_status(self, driver_id: str) -> dict[str, Any]:
        if self._driver_status_seq is not None:
            try:
                return next(self._driver_status_seq)
            except StopIteration:
                return self._driver_status
        return self._driver_status

    def query_cargo(self, driver_id: str, latitude: float, longitude: float) -> dict[str, Any]:
        self.query_cargo_calls.append({"driver_id": driver_id, "latitude": latitude, "longitude": longitude})
        return {"items": self._cargo_items}

    def query_decision_history(self, driver_id: str, step: int) -> dict[str, Any]:
        return {}

    def model_chat_completion(self, payload: dict[str, Any]) -> dict[str, Any]:
        self.captured_payloads.append(payload)
        content = json.dumps(self._llm_action, ensure_ascii=False)
        return {"choices": [{"message": {"content": content}}]}


# ──────────────────────────────────────────────────────
# Fixture helpers
# ──────────────────────────────────────────────────────

def _base_driver_status(**overrides) -> dict[str, Any]:
    status = {
        "driver_id": "D001",
        "name": "张三",
        "truck_length": "9.6米",
        "cost_per_km": 1.5,
        "current_lat": 22.54,
        "current_lng": 114.06,
        "completed_order_count": 0,
        "simulation_progress_minutes": 480,
        "simulation_wall_time": "2026-03-01 08:00:00",
        "preferences": [],
    }
    status.update(overrides)
    return status


def _base_cargo_item(cargo_id="C1", cargo_name="电子产品", **overrides) -> dict[str, Any]:
    item = {
        "cargo": {
            "cargo_id": cargo_id,
            "cargo_name": cargo_name,
            "start": {"city": "深圳市南山区", "lat": 22.53, "lng": 113.93},
            "end": {"city": "广州市白云区", "lat": 23.16, "lng": 113.27},
            "load_time": ["2026-03-01 08:00:00", "2026-03-01 20:00:00"],
            "cost_time_minutes": 180,
            "price": 8000.0,
            "truck_length": ["9.6米"],
        },
        "distance_km": 30.0,
    }
    for k, v in overrides.items():
        if k.startswith("cargo_"):
            item["cargo"][k.replace("cargo_", "")] = v
        else:
            item[k] = v
    return item


def _build_service(
    driver_status: dict[str, Any] | None = None,
    driver_status_sequence: list[dict[str, Any]] | None = None,
    cargo_items: list[dict[str, Any]] | None = None,
    llm_action: dict[str, Any] | None = None,
) -> tuple[ModelDecisionService, FakeSimulationApi]:
    api = FakeSimulationApi(
        driver_status=driver_status,
        driver_status_sequence=driver_status_sequence,
        cargo_items=cargo_items,
        llm_action=llm_action,
    )
    return ModelDecisionService(api), api


def _get_prompt_context(api: FakeSimulationApi) -> dict[str, Any]:
    """从捕获的 payload 中提取 user message 的 JSON 内容"""
    payload = api.captured_payloads[-1]
    user_msg = payload["messages"][-1]["content"]
    return json.loads(user_msg)


# ══════════════════════════════════════════════════════
# A. 正常决策链路
# ══════════════════════════════════════════════════════

def test_take_order():
    svc, _ = _build_service(
        cargo_items=[_base_cargo_item("C1")],
        llm_action={"action": "take_order", "params": {"cargo_id": "C1"}},
    )
    result = svc.decide("D001")
    assert result["action"] == "take_order"
    assert result["params"]["cargo_id"] == "C1"


def test_wait():
    svc, _ = _build_service(
        cargo_items=[],
        llm_action={"action": "wait", "params": {"duration_minutes": 60}},
    )
    result = svc.decide("D001")
    assert result["action"] == "wait"
    assert result["params"]["duration_minutes"] == 60


def test_reposition():
    svc, _ = _build_service(
        cargo_items=[],
        llm_action={"action": "reposition", "params": {"latitude": 31.0, "longitude": 121.0}},
    )
    result = svc.decide("D001")
    assert result["action"] == "reposition"
    assert result["params"]["latitude"] == 31.0
    assert result["params"]["longitude"] == 121.0


# ══════════════════════════════════════════════════════
# B. LLM 异常返回容错
# ══════════════════════════════════════════════════════

def test_invalid_cargo_id_not_rejected():
    """当前实现不做 cargo_id 校验，直接透传"""
    svc, _ = _build_service(
        cargo_items=[_base_cargo_item("C1")],
        llm_action={"action": "take_order", "params": {"cargo_id": "DOES_NOT_EXIST"}},
    )
    result = svc.decide("D001")
    # decide() 不做二次校验，透传 LLM 返回
    assert result["action"] == "take_order"
    assert result["params"]["cargo_id"] == "DOES_NOT_EXIST"


def test_invalid_json_raises():
    class BadApi(FakeSimulationApi):
        def model_chat_completion(self, payload):
            self.captured_payloads.append(payload)
            return {"choices": [{"message": {"content": "not valid json {{{"}}]}

    api = BadApi(cargo_items=[])
    svc = ModelDecisionService(api)
    try:
        svc.decide("D001")
        assert False, "Should have raised ValueError"
    except (ValueError, json.JSONDecodeError):
        pass


# ══════════════════════════════════════════════════════
# C. 过滤边界场景
# ══════════════════════════════════════════════════════

def test_all_cargo_filtered_by_forbidden():
    """全部被禁运品类过滤 → candidates 为空"""
    prefs = [{"content": "不接「电子产品」货源品类", "penalty_amount": 100}]
    svc, api = _build_service(
        driver_status=_base_driver_status(preferences=prefs),
        cargo_items=[
            _base_cargo_item("C1", cargo_name="电子产品"),
            _base_cargo_item("C2", cargo_name="电子产品配件"),
        ],
        llm_action={"action": "wait", "params": {"duration_minutes": 60}},
    )
    svc.decide("D001")
    ctx = _get_prompt_context(api)
    assert ctx["cargo_candidates"] == []


def test_partial_cargo_filtered():
    """5 条中 2 条禁运 → candidates 有 3 条（化工原料不含化学品子串）"""
    prefs = [{"content": "不接「化学品」货源品类", "penalty_amount": 100}]
    items = [
        _base_cargo_item("C1", cargo_name="电子产品"),
        _base_cargo_item("C2", cargo_name="化学品"),
        _base_cargo_item("C3", cargo_name="化工原料"),
        _base_cargo_item("C4", cargo_name="建材"),
        _base_cargo_item("C5", cargo_name="危险化学品"),
    ]
    svc, api = _build_service(
        driver_status=_base_driver_status(preferences=prefs),
        cargo_items=items,
        llm_action={"action": "wait", "params": {"duration_minutes": 60}},
    )
    svc.decide("D001")
    ctx = _get_prompt_context(api)
    assert len(ctx["cargo_candidates"]) == 3


def test_no_filter_all_pass():
    """无偏好约束 → 全部通过"""
    items = [_base_cargo_item(f"C{i}") for i in range(5)]
    svc, api = _build_service(
        cargo_items=items,
        llm_action={"action": "wait", "params": {"duration_minutes": 60}},
    )
    svc.decide("D001")
    ctx = _get_prompt_context(api)
    assert len(ctx["cargo_candidates"]) == 5


# ══════════════════════════════════════════════════════
# D. 状态过期时序
# ══════════════════════════════════════════════════════

def test_query_elapsed_minutes():
    """两次 get_driver_status 时间差 = query_elapsed_minutes"""
    seq = [
        _base_driver_status(simulation_progress_minutes=480),  # 第一次
        _base_driver_status(simulation_progress_minutes=500),  # 第二次（query_cargo 后）
    ]
    svc, api = _build_service(
        driver_status_sequence=seq,
        cargo_items=[_base_cargo_item("C1")],
        llm_action={"action": "take_order", "params": {"cargo_id": "C1"}},
    )
    svc.decide("D001")
    ctx = _get_prompt_context(api)
    assert ctx["query_elapsed_minutes"] == 20


def test_no_time_progress():
    """两次 get_driver_status 时间相同 → query_elapsed_minutes = 0"""
    svc, api = _build_service(
        driver_status=_base_driver_status(simulation_progress_minutes=480),
        cargo_items=[],
        llm_action={"action": "wait", "params": {"duration_minutes": 60}},
    )
    svc.decide("D001")
    ctx = _get_prompt_context(api)
    assert ctx["query_elapsed_minutes"] == 0


# ══════════════════════════════════════════════════════
# E. Prompt 内容校验
# ══════════════════════════════════════════════════════

def test_prompt_cargo_candidates_fields():
    """cargo_candidates 每条包含必要字段"""
    svc, api = _build_service(
        cargo_items=[_base_cargo_item("C1")],
        llm_action={"action": "take_order", "params": {"cargo_id": "C1"}},
    )
    svc.decide("D001")
    ctx = _get_prompt_context(api)
    candidate = ctx["cargo_candidates"][0]
    for key in ("cargo_id", "price", "profit", "deadhead_km", "haul_km",
                "total_minutes", "profit_per_minute", "load_time", "start", "end"):
        assert key in candidate, f"Missing field: {key}"


def test_prompt_driver_constraints():
    """带偏好的 driver → prompt 包含 driver_constraints"""
    prefs = [{"content": "停车休息至少8小时", "penalty_amount": 100}]
    svc, api = _build_service(
        driver_status=_base_driver_status(preferences=prefs),
        cargo_items=[],
        llm_action={"action": "wait", "params": {"duration_minutes": 60}},
    )
    svc.decide("D001")
    ctx = _get_prompt_context(api)
    assert "driver_constraints" in ctx
    assert any("休息" in c for c in ctx["driver_constraints"])


def test_prompt_note_contains_stats():
    """note 包含过滤统计"""
    svc, api = _build_service(
        cargo_items=[_base_cargo_item("C1"), _base_cargo_item("C2")],
        llm_action={"action": "wait", "params": {"duration_minutes": 60}},
    )
    svc.decide("D001")
    ctx = _get_prompt_context(api)
    note = ctx["note"]
    assert "扫描" in note or "共扫描" in note
    assert "通过" in note


def test_prompt_driver_status_fields():
    """driver_status 包含必要字段"""
    svc, api = _build_service(
        cargo_items=[],
        llm_action={"action": "wait", "params": {"duration_minutes": 60}},
    )
    svc.decide("D001")
    ctx = _get_prompt_context(api)
    ds = ctx["driver_status"]
    for key in ("current_lat", "current_lng", "truck_length", "completed_order_count"):
        assert key in ds, f"Missing field in driver_status: {key}"
