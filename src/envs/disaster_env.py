from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple, Any

import numpy as np
import networkx as nx

from ..config import EnvConfig, TeamSpec, default_teams
from .task_generator import Task, generate_tasks
from ..utils.osm import load_osm_graph
from ..utils.routing import Router


@dataclass
class TeamState:
    team_id: int
    team_type: str
    node: int
    busy_until: float = 0.0
    target_task: Optional[int] = None
    last_path: Optional[List[int]] = None
    last_travel_m: float = 0.0


class DisasterRecoveryEnv:
    """
    Event-driven 多团队协同抢修环境（最小版本）：

    - 图：OSMnx 下载的路网图（MultiDiGraph），边带 length(m)
    - 任务：若干受损基础设施节点任务（road/power/water/telecom/gas）
    - 动作：对“空闲团队”选择一个任务ID（或 idle）
    - 转移：选择任务 -> 路由最短路 -> travel + repair -> 到下一次任务完成事件推进时间
    - 奖励（合作式全局 reward）：
        * - remaining_weighted_damage * delta_t
        * - travel_penalty_per_km * travel_km
        * + completion_bonus * (importance*severity) for completed tasks
        * invalid/conflict penalties
    """

    def __init__(self, env_cfg: EnvConfig, teams: Optional[List[TeamSpec]] = None, use_osm: bool = True):
        self.cfg = env_cfg
        self.teams_spec = teams or default_teams()
        assert len(self.teams_spec) >= 4, "至少 4 个团队（agent）"

        self.G: nx.MultiDiGraph = load_osm_graph(
            use_osm=use_osm,
            place_query=self.cfg.map.place_query,
            center_latlon=self.cfg.map.center_latlon,
            dist_m=self.cfg.map.dist_m,
            network_type=self.cfg.map.network_type,
            cache_dir=self.cfg.map.cache_dir,
            simplify=self.cfg.map.simplify,
        )
        self.router = Router(self.G)

        self.node_list = list(self.G.nodes)
        self._node_xy = self._extract_node_xy(self.G)
        self._bbox = self._compute_bbox(self._node_xy)

        self.rng = np.random.default_rng(self.cfg.seed)

        self.tasks: List[Task] = []
        self.team_states: List[TeamState] = []
        self.time_min: float = 0.0

        # 观测维度在 reset 后可确定（与 n_tasks 有关）
        self.obs_dim: Optional[int] = None
        self.n_actions: Optional[int] = None

    # ---------- core API ----------
    def reset(self) -> Dict[int, np.ndarray]:
        self.time_min = 0.0

        self.tasks = generate_tasks(self.G, self.cfg.task, self.rng)
        self.n_actions = len(self.tasks) + 1  # 最后一个为 idle

        depot = self._pick_depot_node()
        self.team_states = [
            TeamState(i, spec.team_type, depot)
            for i, spec in enumerate(self.teams_spec)
        ]

        obs = {ts.team_id: self._build_obs(ts) for ts in self.team_states}
        self.obs_dim = int(next(iter(obs.values())).shape[0])
        return obs

    def step(self, actions: Dict[int, int]) -> Tuple[Dict[int, np.ndarray], float, bool, Dict[str, Any]]:
        # 只对空闲团队接受动作
        available = [ts for ts in self.team_states if self.is_available(ts.team_id)]
        if len(available) == 0:
            # 没有可决策团队：直接推进到下一事件
            return self._advance_to_next_event(extra_reward=0.0, assigned_details=None)

        # 处理分配（冲突解决：同一任务被多个团队选择，按“到达更快”者优先）
        extra_reward = 0.0
        assigned_details: Dict[int, Dict[str, Any]] = {}
        proposals: Dict[int, List[int]] = {}  # task_id -> [team_id...]
        for ts in available:
            a = actions.get(ts.team_id, self.idle_action())
            if a == self.idle_action():
                continue
            if not self._is_action_valid(ts.team_id, a):
                extra_reward -= self.cfg.invalid_action_penalty
                continue
            proposals.setdefault(a, []).append(ts.team_id)

        assignments: Dict[int, int] = {}  # team_id -> task_id
        for task_id, team_ids in proposals.items():
            if len(team_ids) == 1:
                assignments[team_ids[0]] = task_id
                continue

            # 冲突：选 travel_time 最短者
            best_team = None
            best_t = float("inf")
            for tid in team_ids:
                ts = self.team_states[tid]
                task_node = self.tasks[task_id].node
                route = self.router.shortest_path(ts.node, task_node)
                travel_min = route.length_m / self._team_speed_mps(tid) / 60.0
                if travel_min < best_t:
                    best_t = travel_min
                    best_team = tid

            assert best_team is not None
            assignments[best_team] = task_id
            # 其余团队：冲突惩罚
            extra_reward -= self.cfg.conflict_penalty * (len(team_ids) - 1)

        # 执行分配：设置 busy_until 等
        for team_id, task_id in assignments.items():
            ts = self.team_states[team_id]
            task = self.tasks[task_id]
            route = self.router.shortest_path(ts.node, task.node)

            travel_km = route.length_m / 1000.0
            extra_reward -= self.cfg.travel_penalty_per_km * travel_km

            travel_min = route.length_m / self._team_speed_mps(team_id) / 60.0
            repair_min = self._repair_time_min(team_id, task)
            ts.busy_until = self.time_min + travel_min + repair_min
            ts.target_task = task_id
            ts.last_path = route.path
            ts.last_travel_m = route.length_m
            assigned_details[team_id] = {
                "task_id": int(task_id),
                "task_type": task.infra_type,
                "src_node": int(ts.node),
                "dst_node": int(task.node),
                "travel_m": float(route.length_m),
                "travel_min": float(travel_min),
                "repair_min": float(repair_min),
                "path": route.path,
            }

        return self._advance_to_next_event(extra_reward=extra_reward, assigned_details=assigned_details)

    # ---------- helpers ----------
    def idle_action(self) -> int:
        assert self.n_actions is not None
        return self.n_actions - 1

    def is_available(self, team_id: int) -> bool:
        return self.team_states[team_id].busy_until <= self.time_min + 1e-9

    def action_mask(self, team_id: int) -> np.ndarray:
        # True=valid
        mask = np.zeros(self.n_actions, dtype=bool)
        mask[self.idle_action()] = True
        for t in self.tasks:
            if t.repaired:
                continue
            if t.infra_type != self.team_states[team_id].team_type:
                continue
            mask[t.task_id] = True
        return mask

    def _is_action_valid(self, team_id: int, action: int) -> bool:
        if action < 0 or action >= self.n_actions:
            return False
        if action == self.idle_action():
            return True
        task = self.tasks[action]
        if task.repaired:
            return False
        if task.infra_type != self.team_states[team_id].team_type:
            return False
        return True

    def _advance_to_next_event(self, extra_reward: float, assigned_details: Optional[Dict[int, Dict[str, Any]]] = None) -> Tuple[Dict[int, np.ndarray], float, bool, Dict[str, Any]]:
        # 如果所有任务修完 or 超时：结束
        if self._all_repaired() or self.time_min >= self.cfg.max_time_min:
            obs = {ts.team_id: self._build_obs(ts) for ts in self.team_states}
            return obs, 0.0, True, {"time_min": self.time_min, "delta_t": 0.0, "discount": 0.0, "completed": [], "assigned": assigned_details or {}}

        busy_times = [ts.busy_until for ts in self.team_states if ts.busy_until > self.time_min + 1e-9]
        if not busy_times:
            # 没有团队在忙：推进 1 分钟避免死循环
            next_time = min(self.time_min + 1.0, self.cfg.max_time_min)
        else:
            next_time = min(busy_times)

        delta_t = max(1e-6, float(next_time - self.time_min))

        remaining_damage = self._remaining_weighted_damage()
        reward = -(remaining_damage * delta_t)

        completed = []
        # 到达 next_time 时完成的任务
        for ts in self.team_states:
            if ts.busy_until <= next_time + 1e-9 and ts.target_task is not None:
                task = self.tasks[ts.target_task]
                if not task.repaired:
                    task.repaired = True
                    completed.append(task.task_id)
                    reward += self.cfg.completion_bonus * (task.importance * task.severity)
                # 更新团队位置到任务点
                ts.node = task.node
                ts.target_task = None
                ts.last_path = ts.last_path
                ts.last_travel_m = ts.last_travel_m

        self.time_min = next_time

        reward += extra_reward

        done = self._all_repaired() or self.time_min >= self.cfg.max_time_min

        obs = {ts.team_id: self._build_obs(ts) for ts in self.team_states}

        discount = float(self.cfg.gamma ** (delta_t / self.cfg.time_unit_min))

        info = {
            "time_min": self.time_min,
            "delta_t": delta_t,
            "discount": discount,
            "completed": completed,
            "remaining_damage": remaining_damage,
            "assigned": assigned_details or {},
        }
        return obs, float(reward), bool(done), info

    def _remaining_weighted_damage(self) -> float:
        return float(sum(t.importance * t.severity for t in self.tasks if not t.repaired))

    def _all_repaired(self) -> bool:
        return all(t.repaired for t in self.tasks)

    def _team_speed_mps(self, team_id: int) -> float:
        return float(self.teams_spec[team_id].speed_mps)

    def _repair_time_min(self, team_id: int, task: Task) -> float:
        spec = self.teams_spec[team_id]
        base = float(spec.base_repair_min)
        rate = float(spec.repair_rate)
        return base * float(task.severity) / max(1e-6, rate)

    def _extract_node_xy(self, G: nx.MultiDiGraph) -> Dict[int, Tuple[float, float]]:
        xy = {}
        for n, data in G.nodes(data=True):
            x = data.get("x", 0.0)
            y = data.get("y", 0.0)
            xy[int(n)] = (float(x), float(y))
        return xy

    def _compute_bbox(self, xy: Dict[int, Tuple[float, float]]) -> Tuple[float, float, float, float]:
        xs = [p[0] for p in xy.values()]
        ys = [p[1] for p in xy.values()]
        return (min(xs), min(ys), max(xs), max(ys))

    def _norm_xy(self, node: int) -> Tuple[float, float]:
        x, y = self._node_xy[int(node)]
        minx, miny, maxx, maxy = self._bbox
        nx_ = (x - minx) / max(1e-6, (maxx - minx))
        ny_ = (y - miny) / max(1e-6, (maxy - miny))
        return float(nx_), float(ny_)

    def _build_obs(self, ts: TeamState) -> np.ndarray:
        # agent features
        team_types = list(self.cfg.task.infra_types)
        team_onehot = np.zeros(len(team_types), dtype=np.float32)
        team_onehot[team_types.index(ts.team_type)] = 1.0

        x, y = self._norm_xy(ts.node)
        time_norm = np.float32(self.time_min / max(1e-6, self.cfg.max_time_min))

        agent_feat = np.concatenate([team_onehot, np.array([x, y, time_norm], dtype=np.float32)], axis=0)

        # task features (fixed-order)
        task_feats = []
        for t in self.tasks:
            repaired = 1.0 if t.repaired else 0.0
            type_onehot = np.zeros(len(team_types), dtype=np.float32)
            type_onehot[team_types.index(t.infra_type)] = 1.0

            tx, ty = self._norm_xy(t.node)
            # 使用欧氏距离的近似（更快）；你也可以改成 shortest-path distance
            dist = float(((x - tx) ** 2 + (y - ty) ** 2) ** 0.5)
            dist = np.float32(min(1.0, dist))

            sev = np.float32(t.severity)
            imp = np.float32(t.importance / 5.0)

            task_feats.append(np.concatenate([
                np.array([repaired], dtype=np.float32),
                type_onehot,
                np.array([sev, imp, tx, ty, dist], dtype=np.float32),
            ], axis=0))

        obs = np.concatenate([agent_feat] + task_feats, axis=0).astype(np.float32)
        return obs

    def _pick_depot_node(self) -> int:
        # depot 选在图中心附近（用随机节点近似即可）
        return int(self.rng.choice(self.node_list))

    # ---------- reporting ----------
    def snapshot_schedule(self) -> List[Dict[str, Any]]:
        rows = []
        for ts in self.team_states:
            rows.append({
                "team_id": ts.team_id,
                "team_type": ts.team_type,
                "node": ts.node,
                "time_min": self.time_min,
                "last_travel_m": ts.last_travel_m,
                "last_path_len": 0 if ts.last_path is None else len(ts.last_path),
            })
        return rows
