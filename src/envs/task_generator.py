from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Tuple

import numpy as np
import networkx as nx

from ..config import TaskConfig


@dataclass
class Task:
    task_id: int
    infra_type: str
    node: int
    severity: float
    importance: float
    repaired: bool = False


def generate_tasks(G: nx.MultiDiGraph, cfg: TaskConfig, rng: np.random.Generator) -> List[Task]:
    nodes = list(G.nodes)
    if len(nodes) < max(20, cfg.n_tasks):
        # 太小的图：允许重复抽样，但会尽量避免
        nodes = nodes * (max(1, (cfg.n_tasks // max(1, len(nodes))) + 1))

    # 每类分配任务数
    mix = np.array(cfg.infra_mix, dtype=float)
    mix = mix / mix.sum()
    counts = np.floor(mix * cfg.n_tasks).astype(int)
    # 处理四舍五入误差
    while counts.sum() < cfg.n_tasks:
        counts[np.argmax(mix - counts / max(1, cfg.n_tasks))] += 1
    while counts.sum() > cfg.n_tasks:
        counts[np.argmax(counts)] -= 1

    picked = set()
    tasks: List[Task] = []
    task_id = 0
    for infra_type, c in zip(cfg.infra_types, counts):
        for _ in range(int(c)):
            # 尽量避免重复
            for __ in range(50):
                n = int(rng.choice(nodes))
                if n not in picked:
                    picked.add(n)
                    break
            else:
                n = int(rng.choice(nodes))

            sev = float(rng.uniform(cfg.severity_min, cfg.severity_max))
            imp = float(rng.uniform(cfg.importance_min, cfg.importance_max))
            tasks.append(Task(task_id, infra_type, n, sev, imp, repaired=False))
            task_id += 1

    return tasks
