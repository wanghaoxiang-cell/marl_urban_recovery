from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, Tuple, List


@dataclass
class MapConfig:
    # 优先使用 place_query 走 Nominatim；失败则用 center_latlon + dist_m
    place_query: str = "长江路街道, 黄岛区, 青岛市, 山东省, 中国"
    center_latlon: Tuple[float, float] = (35.97191, 120.16383)  # 兜底：长江路街道中心点
    dist_m: int = 3500
    network_type: str = "drive"
    cache_dir: str = "graph_cache"
    simplify: bool = True


@dataclass
class TaskConfig:
    n_tasks: int = 12
    # 5 类基础设施，对应 5 个团队（agent）
    infra_types: Tuple[str, ...] = ("road", "power", "water", "telecom", "gas")
    # 每类任务占比（会按比例分配到总任务数）
    infra_mix: Tuple[float, ...] = (0.25, 0.2, 0.2, 0.2, 0.15)
    severity_min: float = 0.3
    severity_max: float = 1.0
    importance_min: float = 1.0
    importance_max: float = 5.0


@dataclass
class TeamSpec:
    team_type: str
    speed_mps: float          # 路网上移动速度
    repair_rate: float        # >1 更快
    base_repair_min: float    # 基础修复时间（分钟）


def default_teams() -> List[TeamSpec]:
    # 速度/修复参数你可在论文里标定
    return [
        TeamSpec("road",   speed_mps=6.0,  repair_rate=1.00, base_repair_min=35.0),
        TeamSpec("power",  speed_mps=7.0,  repair_rate=1.05, base_repair_min=45.0),
        TeamSpec("water",  speed_mps=6.5,  repair_rate=1.00, base_repair_min=50.0),
        TeamSpec("telecom",speed_mps=8.0,  repair_rate=1.10, base_repair_min=40.0),
        TeamSpec("gas",    speed_mps=7.0,  repair_rate=0.95, base_repair_min=55.0),
    ]


@dataclass
class EnvConfig:
    map: MapConfig = field(default_factory=MapConfig)
    task: TaskConfig = field(default_factory=TaskConfig)

    seed: int = 42

    # reward 设计（你可以换成更严格的目标函数，如最小化加权功能损失/恢复时间等）
    travel_penalty_per_km: float = 0.10
    invalid_action_penalty: float = 1.0
    conflict_penalty: float = 0.5
    completion_bonus: float = 2.0

    # 每个 event-step 的折扣：discount = gamma ** (delta_t / time_unit_min)
    gamma: float = 0.98
    time_unit_min: float = 10.0

    # episode 截止（分钟）
    max_time_min: float = 8 * 60.0


@dataclass
class TrainConfig:
    episodes: int = 120
    max_event_steps: int = 200

    # DQN
    lr: float = 1e-3
    batch_size: int = 256
    buffer_size: int = 50_000
    start_learning_after: int = 1000
    train_every: int = 1
    target_update_every: int = 200
    grad_clip: float = 5.0

    eps_start: float = 1.0
    eps_end: float = 0.08
    eps_decay_steps: int = 8000

    hidden_sizes: Tuple[int, int] = (256, 256)

