# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

This is the **天池 Agent 开发大赛 - 司机找货 Agent 连续决策仿真赛** (Tianchi Agent Development Competition). It's a freight/logistics simulation where AI agents make continuous decisions for truck drivers over a simulated month.

- **Language**: Python (100%)
- **Dependencies**: `numpy>=1.26.0`, `requests>=2.32.0`
- **Model API**: OpenAI-compatible (DashScope/qwen3.5-flash by default)

## Architecture

Dependency direction: `simkit` ← `agent` ← `server`

**simkit/**: Simulation kernel (framework-agnostic)
- `ports.py`: Protocol definitions (`AgentDecisionPort`, `SimulationApiPort`)
- `cargo_repository.py`: In-memory cargo indexing with Haversine distance
- `driver_state_manager.py`: Driver state and simulation time management
- `simulation_actions.py`: Pure functions implementing `take_order`, `wait`, `reposition`

**agent/**: Participant decision logic
- `model_decision_service.py`: LLM-based decision implementation using `SimulationApiPort`

**server/bench/**: Evaluation orchestration
- `evaluation_runner.py`: Entry point, loads config, runs simulation
- `simulation_orchestrator.py`: Main simulation loop, drives agents
- `embedded_agent.py`: In-process decision environment
- `model_gateway_client.py`: HTTP client for model API (OpenAI-compatible)

## Common Commands

```bash
# Install dependencies
cd demo/server
pip install -r requirements.txt

# Run simulation (requires config.json or env var)
cd demo/server
python main.py

# Run with custom config
cd demo/server
python main.py /path/to/config.json

# Run with max steps limit (debug)
cd demo/server
python main.py --max-steps 100

# Calculate income from results
cd demo
python calc_monthly_income.py
```

## Configuration

Copy `demo/server/config/config.example.json` to `demo/server/config/config.json` and set:
- `model_api_key`: API key for model service
- Or set environment variable: `DASHSCOPE_API_KEY` or `TIANCHI_MODEL_API_KEY` (preferred, keeps secrets out of files)

Key settings in config:
- `model_name`: Default is `qwen3.5-flash`
- `simulation_duration_days`: Simulation length (default 1 day)
- `simulation_max_steps`: Maximum decision steps (default 20000)
- `reposition_speed_km_per_hour`: Truck speed for repositioning (60 km/h)

## Critical Constraints

**Agent MUST NOT** directly read `server/data/cargo_dataset.jsonl`, `server/data/drivers.json`, or any raw data files. All data access must go through `SimulationApiPort`:
- `get_driver_status(driver_id)` - Get driver state and preferences
- `query_cargo(driver_id, lat, lng)` - Get nearest cargo candidates (k=100)
- `query_decision_history(driver_id, step)` - Get session history (from memory, not disk)
- `model_chat_completion(payload)` - Call LLM API

See `demo/simkit/ports.py` for Protocol definitions.

## Action Space

Agents return one of three actions:
1. `take_order`: `{"action": "take_order", "params": {"cargo_id": "C123"}}`
2. `wait`: `{"action": "wait", "params": {"duration_minutes": 60}}`
3. `reposition`: `{"action": "reposition", "params": {"latitude": 31.0, "longitude": 121.0}}`

## Results Location

All outputs go to `demo/results/` (sibling to `server/`):
- `actions_*.jsonl`: Per-driver action logs
- `history/`: Archived previous runs
- `run_summary_202603.json`: Simulation summary
- `monthly_income_202603.json`: Income calculation output

Note: `demo/results/` is in `.gitignore` and should not be committed.

## Simulation Time

Time is tracked as minutes since `2026-03-01 00:00:00`. Cargo has `load_time` windows [start, end] in wall-clock time. Taking an order fails if current simulation time exceeds the load window end.

## Project Rules

- **Testing pyramid**: See `docs/testing-rules.md` — L0 静态检查 + 任务逻辑合规 → L1 单规则测试 → L2 固定案例回放 → L3 短周期小仿真 → L4 完整月度评测

## Data Files (Read-Only, Server-Only)

- `demo/server/data/cargo_dataset.jsonl`: Freight cargo records (cargo_id, price, cost_time_minutes, start/end coordinates, load_time window)
- `demo/server/data/drivers.json`: 10 drivers (D001-D010) with truck specs, cost_per_km, preferences (rest requirements, forbidden types, geographic constraints)
