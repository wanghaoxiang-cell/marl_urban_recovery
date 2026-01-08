from __future__ import annotations

import os
from typing import Optional, Tuple

import networkx as nx


def load_osm_graph(
    *,
    use_osm: bool,
    place_query: str,
    center_latlon: Tuple[float, float],
    dist_m: int,
    network_type: str,
    cache_dir: str,
    simplify: bool = True,
) -> nx.MultiDiGraph:
    """
    1) 优先用 place_query 走 Nominatim：graph_from_place
    2) 失败则用 center_latlon + dist_m：graph_from_point
    3) 自动缓存为 graphml，避免重复下载
    """
    if not use_osm:
        return _make_toy_graph()

    os.makedirs(cache_dir, exist_ok=True)
    cache_path = os.path.join(cache_dir, _safe_filename(f"{place_query}_{dist_m}_{network_type}.graphml"))

    if os.path.exists(cache_path):
        try:
            import osmnx as ox
            G = ox.load_graphml(cache_path)
            return G
        except Exception:
            pass

    import osmnx as ox

    try:
        G = ox.graph_from_place(place_query, network_type=network_type, simplify=simplify)
    except Exception:
        lat, lon = center_latlon
        G = ox.graph_from_point((lat, lon), dist=dist_m, network_type=network_type, simplify=simplify)

    # 确保有长度属性（OSMnx 一般自带）
    if len(G.edges) > 0:
        u, v, k, data = next(iter(G.edges(keys=True, data=True)))
        if "length" not in data:
            G = ox.add_edge_lengths(G)

    try:
        ox.save_graphml(G, cache_path)
    except Exception:
        pass

    return G


def _safe_filename(name: str) -> str:
    keep = []
    for ch in name:
        if ch.isalnum() or ch in ("-", "_", "."):
            keep.append(ch)
        else:
            keep.append("_")
    return "".join(keep)


def _make_toy_graph() -> nx.MultiDiGraph:
    # 离线/无 OSMnx 时的最小可运行玩具图
    G = nx.MultiDiGraph()
    coords = {
        0: (0.0, 0.0),
        1: (1.0, 0.0),
        2: (2.0, 0.0),
        3: (0.0, 1.0),
        4: (1.0, 1.0),
        5: (2.0, 1.0),
        6: (0.0, 2.0),
        7: (1.0, 2.0),
        8: (2.0, 2.0),
    }
    for n, (x, y) in coords.items():
        G.add_node(n, x=x, y=y)

    def add(a, b):
        dist = ((coords[a][0]-coords[b][0])**2 + (coords[a][1]-coords[b][1])**2) ** 0.5 * 1000
        G.add_edge(a, b, length=dist)
        G.add_edge(b, a, length=dist)

    for a, b in [(0,1),(1,2),(3,4),(4,5),(6,7),(7,8),(0,3),(3,6),(1,4),(4,7),(2,5),(5,8)]:
        add(a,b)

    return G
