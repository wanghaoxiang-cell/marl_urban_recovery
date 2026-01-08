from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Tuple, Optional

import networkx as nx


@dataclass
class RouteResult:
    path: List[int]
    length_m: float


class Router:
    """
    简单的 shortest-path 路由器，带缓存。
    """
    def __init__(self, G: nx.MultiDiGraph):
        # 转成 DiGraph 会丢多重边信息，这里保留 MultiDiGraph 也可用 Dijkstra
        self.G = G
        self._len_cache: Dict[Tuple[int, int], float] = {}
        self._path_cache: Dict[Tuple[int, int], List[int]] = {}

    def shortest_path(self, src: int, dst: int) -> RouteResult:
        key = (src, dst)
        if key in self._len_cache and key in self._path_cache:
            return RouteResult(self._path_cache[key], self._len_cache[key])

        # networkx 对 MultiDiGraph 的 weighted shortest path 默认会选择最小权重边
        path = nx.shortest_path(self.G, src, dst, weight="length")
        length = self._path_length(path)

        self._path_cache[key] = path
        self._len_cache[key] = length
        return RouteResult(path, length)

    def _path_length(self, path: List[int]) -> float:
        total = 0.0
        for u, v in zip(path[:-1], path[1:]):
            # MultiDiGraph: 可能有多条边，取最短 length
            datas = self.G.get_edge_data(u, v)
            if not datas:
                continue
            best = min(d.get("length", 0.0) for d in datas.values())
            total += float(best)
        return total
