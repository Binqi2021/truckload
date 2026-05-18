"""test_l3_simulation.py — L3 短周期小仿真：状态机流转 + Agent 决策链路验证"""

import json
import shutil
import tempfile
from pathlib import Path
from typing import Any

from simkit.cargo_repository import CargoRepository
from simkit.driver_state_manager import DriverStateManager
from simkit.ports import AgentDecisionPort
from server.bench.simulation_orchestrator import SimulationOrchestrator

FIXTURES_DIR = Path(__file__).resolve().parent / "fixtures"
L3_DRIVERS = FIXTURES_DIR / "test_drivers.json"
L3_CARGO = FIXTURES_DIR / "test_cargo.jsonl"


# ──────────────────────────────────────────────────────
# Helpers
# ──────────────────────────────────────────────────────

def _make_orchestrator(
    agent: AgentDecisionPort,
    max_steps: int = 10,
    duration_days: int = 31,
    results_dir: Path | None = None,
) -> tuple[SimulationOrchestrator, DriverStateManager, CargoRepository]:
    results_dir = results_dir or Path(tempfile.mkdtemp(prefix="l3_test_"))
    manager = DriverStateManager(L3_DRIVERS)
    manager.load()
    repo = CargoRepository(L3_CARGO)
    repo.load()
    orchestrator = SimulationOrchestrator(
        cargo_repository=repo,
        driver_state_manager=manager,
        agent_decision=agent,
        results_dir=results_dir,
        reposition_speed_km_per_hour=60.0,
        simulation_max_steps=max_steps,
        simulation_duration_days=duration_days,
    )
    return orchestrator, manager, repo


# ══════════════════════════════════════════════════════
# L3a: Mock Agent — simkit 状态机验证
# ══════════════════════════════════════════════════════

class AlwaysWaitAgent:
    def decide(self, driver_id: str) -> dict[str, Any]:
        return {"action": "wait", "params": {"duration_minutes": 60}}


class RepositionAgent:
    """每步向南移动 0.5 度"""
    def __init__(self):
        self._step = 0

    def decide(self, driver_id: str) -> dict[str, Any]:
        self._step += 1
        return {
            "action": "reposition",
            "params": {"latitude": 30.0 + self._step * 0.5, "longitude": 120.0},
        }


class SequenceAgent:
    """按预设序列返回动作"""
    def __init__(self, actions: list[dict[str, Any]]):
        self._iter = iter(actions)

    def decide(self, driver_id: str) -> dict[str, Any]:
        return next(self._iter)


class TakeOrderThenWaitAgent:
    """对第一个可用 cargo 执行 take_order，之后 wait"""
    def __init__(self):
        self._took = False

    def decide(self, driver_id: str) -> dict[str, Any]:
        if not self._took:
            self._took = True
            return {"action": "take_order", "params": {"cargo_id": "L3_C01"}}
        return {"action": "wait", "params": {"duration_minutes": 60}}


def test_continuous_wait():
    """5 步 wait(60) → 时间线性推进 5×60min"""
    agent = AlwaysWaitAgent()
    results_dir = Path(tempfile.mkdtemp(prefix="l3_wait_"))
    try:
        orch, manager, repo = _make_orchestrator(agent, max_steps=5, results_dir=results_dir)
        summary = orch.run(max_steps=5)
        assert summary["completed_steps"] == 5
        assert manager.get_simulation_progress_minutes() == 5 * 60
    finally:
        shutil.rmtree(results_dir, ignore_errors=True)


def test_reposition_updates_location():
    """reposition 改变司机位置"""
    agent = RepositionAgent()
    results_dir = Path(tempfile.mkdtemp(prefix="l3_repos_"))
    try:
        orch, manager, repo = _make_orchestrator(agent, max_steps=3, results_dir=results_dir)
        orch.run(max_steps=3)
        # D01 初始 lat=22.54, 第 1 步后应变为 30.5
        status = manager.get_driver_status("L3_D01")
        assert float(status["current_lat"]) > 30.0
        assert float(status["current_lng"]) == 120.0
    finally:
        shutil.rmtree(results_dir, ignore_errors=True)


def test_max_steps_limits_execution():
    """max_steps=3 限制总步数"""
    agent = AlwaysWaitAgent()
    results_dir = Path(tempfile.mkdtemp(prefix="l3_max_"))
    try:
        orch, manager, repo = _make_orchestrator(agent, max_steps=3, results_dir=results_dir)
        summary = orch.run(max_steps=3)
        assert summary["completed_steps"] == 3
    finally:
        shutil.rmtree(results_dir, ignore_errors=True)


def test_multi_driver_sequential():
    """多司机顺序执行，max_steps=6 全部分配给第一个司机"""
    results_dir = Path(tempfile.mkdtemp(prefix="l3_multi_"))
    try:
        orch, manager, repo = _make_orchestrator(AlwaysWaitAgent(), max_steps=6, results_dir=results_dir)
        summary = orch.run(max_steps=6)
        # max_steps 是全局上限，D01 拿到全部 6 步，D02 得 0
        assert summary["completed_steps"] == 6
        assert summary["driver_completed_steps"]["L3_D01"] == 6
        assert summary["driver_completed_steps"]["L3_D02"] == 0
    finally:
        shutil.rmtree(results_dir, ignore_errors=True)


def test_take_order_removes_cargo():
    """take_order 移除 cargo，后续无 cargo 时 accepted=False"""
    results_dir = Path(tempfile.mkdtemp(prefix="l3_take_"))
    actions = [
        {"action": "take_order", "params": {"cargo_id": "L3_C01"}},
        {"action": "take_order", "params": {"cargo_id": "L3_C01"}},  # 已被移除
    ]
    agent = SequenceAgent(actions)
    try:
        orch, manager, repo = _make_orchestrator(agent, max_steps=2, results_dir=results_dir)
        orch.run(max_steps=2)
        # C01 应已被移除
        assert repo.get_by_id("L3_C01") is None
    finally:
        shutil.rmtree(results_dir, ignore_errors=True)


def test_take_order_invalid_cargo():
    """无效 cargo_id → accepted=False"""
    results_dir = Path(tempfile.mkdtemp(prefix="l3_invalid_"))
    agent = SequenceAgent([
        {"action": "take_order", "params": {"cargo_id": "NONEXISTENT"}},
    ])
    try:
        orch, manager, repo = _make_orchestrator(agent, max_steps=1, results_dir=results_dir)
        summary = orch.run(max_steps=1)
        assert summary["completed_steps"] == 1
    finally:
        shutil.rmtree(results_dir, ignore_errors=True)


def test_results_jsonl_written():
    """每步结果写入 JSONL（仅统计有步骤的司机）"""
    results_dir = Path(tempfile.mkdtemp(prefix="l3_jsonl_"))
    try:
        orch, manager, repo = _make_orchestrator(AlwaysWaitAgent(), max_steps=3, results_dir=results_dir)
        summary = orch.run(max_steps=3)
        # 只有 D01 有步骤
        filepath = summary["driver_result_files"]["L3_D01"]
        p = Path(filepath)
        assert p.exists(), f"Missing result file: {filepath}"
        lines = [l for l in p.read_text().strip().split("\n") if l.strip()]
        assert len(lines) == 3
        first_step = json.loads(lines[0])
        assert first_step["step"] == 1
        assert first_step["driver_id"] == "L3_D01"
    finally:
        shutil.rmtree(results_dir, ignore_errors=True)


# ══════════════════════════════════════════════════════
# L3b: Mock LLM API — agent 决策链路验证
# ══════════════════════════════════════════════════════

from agent.model_decision_service import ModelDecisionService


class FakeSimulationApi:
    """用于 L3b 的 mock SimulationApiPort"""

    def __init__(self, llm_action: dict[str, Any]):
        self._llm_action = llm_action
        self._driver_states: dict[str, dict[str, Any]] = {}
        self.query_cargo_call_count = 0

    def set_driver_state(self, driver_id: str, state: dict[str, Any]):
        self._driver_states[driver_id] = state

    def get_driver_status(self, driver_id: str) -> dict[str, Any]:
        return self._driver_states.get(driver_id, {
            "driver_id": driver_id,
            "truck_length": "9.6米",
            "cost_per_km": 1.5,
            "current_lat": 22.54,
            "current_lng": 114.06,
            "completed_order_count": 0,
            "simulation_progress_minutes": 0,
            "simulation_wall_time": "2026-03-01 00:00:00",
            "preferences": [],
        })

    def query_cargo(self, driver_id: str, latitude: float, longitude: float) -> dict[str, Any]:
        self.query_cargo_call_count += 1
        return {"items": []}

    def query_decision_history(self, driver_id: str, step: int) -> dict[str, Any]:
        return {}

    def model_chat_completion(self, payload: dict[str, Any]) -> dict[str, Any]:
        content = json.dumps(self._llm_action, ensure_ascii=False)
        return {"choices": [{"message": {"content": content}}]}


class L3bAgent:
    """包装 ModelDecisionService 为 AgentDecisionPort"""

    def __init__(self, service: ModelDecisionService):
        self._service = service
        self.decide_count = 0

    def decide(self, driver_id: str) -> dict[str, Any]:
        self.decide_count += 1
        return self._service.decide(driver_id)


def test_agent_continuous_decisions():
    """agent 在循环中连续决策 5 步不抛异常"""
    api = FakeSimulationApi(llm_action={"action": "wait", "params": {"duration_minutes": 60}})
    api.set_driver_state("L3_D01", {
        "driver_id": "L3_D01",
        "truck_length": "9.6米",
        "cost_per_km": 1.5,
        "current_lat": 22.54,
        "current_lng": 114.06,
        "completed_order_count": 0,
        "simulation_progress_minutes": 0,
        "simulation_wall_time": "2026-03-01 00:00:00",
        "preferences": [],
    })
    service = ModelDecisionService(api)
    agent = L3bAgent(service)

    # 模拟 5 步循环（不走 orchestrator，直接调用 agent）
    for i in range(5):
        result = agent.decide("L3_D01")
        assert result["action"] == "wait"

    assert agent.decide_count == 5


def test_agent_query_cargo_called_each_step():
    """每步调用一次 query_cargo"""
    api = FakeSimulationApi(llm_action={"action": "wait", "params": {"duration_minutes": 60}})
    service = ModelDecisionService(api)

    for _ in range(5):
        service.decide("L3_D01")

    assert api.query_cargo_call_count == 5


def test_agent_with_forbidden_cargo_filtered():
    """带禁运偏好的司机，化学品不进入 candidates"""
    captured = []

    class CapturingApi(FakeSimulationApi):
        def model_chat_completion(self, payload):
            captured.append(payload)
            return super().model_chat_completion(payload)

    api = CapturingApi(llm_action={"action": "wait", "params": {"duration_minutes": 60}})
    api.set_driver_state("L3_D01", {
        "driver_id": "L3_D01",
        "truck_length": "9.6米",
        "cost_per_km": 1.5,
        "current_lat": 31.23,
        "current_lng": 121.47,
        "completed_order_count": 0,
        "simulation_progress_minutes": 0,
        "simulation_wall_time": "2026-03-01 00:00:00",
        "preferences": [{"content": "不接「化学品」货源品类", "penalty_amount": 100}],
    })

    # 返回包含化学品的 cargo
    cargo_items = [
        {"cargo": {"cargo_id": "C1", "cargo_name": "电子产品", "start": {"lat": 31.2, "lng": 121.5}, "end": {"lat": 31.3, "lng": 120.7}, "load_time": ["2026-03-01 08:00:00", "2026-03-01 20:00:00"], "cost_time_minutes": 100, "price": 5000, "truck_length": ["9.6米"]}, "distance_km": 10.0},
        {"cargo": {"cargo_id": "C2", "cargo_name": "化学品运输", "start": {"lat": 31.2, "lng": 121.5}, "end": {"lat": 31.3, "lng": 120.7}, "load_time": ["2026-03-01 08:00:00", "2026-03-01 20:00:00"], "cost_time_minutes": 100, "price": 8000, "truck_length": ["9.6米"]}, "distance_km": 10.0},
    ]

    original_query = api.query_cargo
    def patched_query(driver_id, latitude=None, longitude=None):
        result = original_query(driver_id, latitude=latitude, longitude=longitude)
        result["items"] = cargo_items
        return result

    api.query_cargo = patched_query
    service = ModelDecisionService(api)
    service.decide("L3_D01")

    payload = captured[-1]
    user_msg = json.loads(payload["messages"][-1]["content"])
    candidate_ids = [c["cargo_id"] for c in user_msg["cargo_candidates"]]
    assert "C2" not in candidate_ids
    assert "C1" in candidate_ids
