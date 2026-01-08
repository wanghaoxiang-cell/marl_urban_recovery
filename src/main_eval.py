from __future__ import annotations

import argparse
import csv
import os
import time

import numpy as np

from .config import EnvConfig
from .envs import DisasterRecoveryEnv
from .agents import SharedDQNAgent, DQNHyperParams
from .utils.seed import set_global_seed


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=str, default="outputs/latest.pt")
    parser.add_argument("--use_osm", type=int, default=1)
    parser.add_argument("--outdir", type=str, default="outputs")
    parser.add_argument("--max_steps", type=int, default=600)
    args = parser.parse_args()

    env_cfg = EnvConfig()
    set_global_seed(env_cfg.seed)

    env = DisasterRecoveryEnv(env_cfg, use_osm=bool(args.use_osm))
    obs = env.reset()

    obs_dim = env.obs_dim
    n_actions = env.n_actions

    agent = SharedDQNAgent(obs_dim, n_actions, DQNHyperParams(), device="cpu")
    agent.load(args.model)

    done = False
    schedule_rows = []

    # greedy rollout（批量前向）
    for step_i in range(int(args.max_steps)):
        if done:
            break

        actions = {}
        avail_ids = [tid for tid in range(len(env.team_states)) if env.is_available(tid)]
        if avail_ids:
            obs_batch = np.stack([obs[tid] for tid in avail_ids], axis=0).astype(np.float32)
            q_batch = agent.q_values(obs_batch)  # [B, A]

            for i, team_id in enumerate(avail_ids):
                mask = env.action_mask(team_id)
                valid_idx = np.where(mask)[0]
                if len(valid_idx) == 0:
                    a = env.idle_action()
                else:
                    q = q_batch[i].copy()
                    q[~mask.astype(bool)] = -1e9
                    a = int(np.argmax(q))
                actions[team_id] = a

        next_obs, reward, done, info = env.step(actions)

        # 记录：本轮“决策分配”(assigned) + “完成”(completed)
        assigned = info.get("assigned", {})  # team_id -> details
        completed = info.get("completed", [])

        for team_id, ts in enumerate(env.team_states):
            det = assigned.get(team_id)
            schedule_rows.append({
                "time_min": env.time_min,
                "step_i": step_i,
                "team_id": ts.team_id,
                "team_type": ts.team_type,
                "current_node": ts.node,
                "decision_task": -1 if det is None else det["task_id"],
                "decision_task_type": "" if det is None else det["task_type"],
                "src_node": -1 if det is None else det["src_node"],
                "dst_node": -1 if det is None else det["dst_node"],
                "travel_m": 0.0 if det is None else det["travel_m"],
                "travel_min": 0.0 if det is None else det["travel_min"],
                "repair_min": 0.0 if det is None else det["repair_min"],
                "path_nodes": "" if det is None else "->".join(map(str, det["path"])),
                "completed_tasks": ",".join(map(str, completed)),
                "remaining_damage": float(info.get("remaining_damage", 0.0)),
                "reward": float(reward),
            })

        if step_i % 50 == 0:
            print(f"[eval] step={step_i} time={env.time_min:.1f}min remaining_damage={info.get('remaining_damage', 0.0):.2f}")

        obs = next_obs

        if env.time_min >= env_cfg.max_time_min:
            break

    os.makedirs(args.outdir, exist_ok=True)
    run_dir = os.path.join(args.outdir, time.strftime("eval_%Y%m%d_%H%M%S"))
    os.makedirs(run_dir, exist_ok=True)
    csv_path = os.path.join(run_dir, "schedule.csv")

    if schedule_rows:
        with open(csv_path, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(schedule_rows[0].keys()))
            writer.writeheader()
            writer.writerows(schedule_rows)

    # 输出摘要
    n_done = sum(1 for t in env.tasks if t.repaired)
    print(f"Done tasks: {n_done}/{len(env.tasks)} | final time: {env.time_min:.1f} min")
    print("Saved schedule to:", csv_path)

    for t in env.tasks:
        print(f"Task {t.task_id:02d} [{t.infra_type}] node={t.node} severity={t.severity:.2f} imp={t.importance:.1f} repaired={t.repaired}")


if __name__ == "__main__":
    main()
