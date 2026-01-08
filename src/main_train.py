from __future__ import annotations

import argparse
import os
import time
from dataclasses import asdict

import numpy as np
from tqdm import trange

from .config import EnvConfig, TrainConfig
from .envs import DisasterRecoveryEnv
from .agents import SharedDQNAgent, DQNHyperParams, ReplayBuffer
from .utils.seed import set_global_seed


def linear_schedule(start: float, end: float, t: int, t_end: int) -> float:
    if t >= t_end:
        return end
    frac = t / max(1, t_end)
    return float(start + frac * (end - start))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--episodes", type=int, default=80)
    parser.add_argument("--use_osm", type=int, default=1)
    parser.add_argument("--outdir", type=str, default="outputs")
    args = parser.parse_args()

    env_cfg = EnvConfig()
    tr_cfg = TrainConfig(episodes=args.episodes)

    set_global_seed(env_cfg.seed)

    env = DisasterRecoveryEnv(env_cfg, use_osm=bool(args.use_osm))
    obs = env.reset()
    obs_dim = env.obs_dim
    n_actions = env.n_actions

    hp = DQNHyperParams(
        lr=tr_cfg.lr,
        gamma=env_cfg.gamma,
        grad_clip=tr_cfg.grad_clip,
        target_update_every=tr_cfg.target_update_every,
        hidden_sizes=tr_cfg.hidden_sizes,
    )
    agent = SharedDQNAgent(obs_dim=obs_dim, n_actions=n_actions, hp=hp, device="cpu")
    rb = ReplayBuffer(obs_dim=obs_dim, n_actions=n_actions, capacity=tr_cfg.buffer_size, seed=env_cfg.seed)

    os.makedirs(args.outdir, exist_ok=True)
    run_dir = os.path.join(args.outdir, time.strftime("run_%Y%m%d_%H%M%S"))
    os.makedirs(run_dir, exist_ok=True)

    # 软链接 latest（Windows 可能不支持）
    latest_path = os.path.join(args.outdir, "latest.pt")

    global_step = 0
    losses = []

    for ep in trange(tr_cfg.episodes, desc="train"):
        obs = env.reset()
        done = False
        ep_reward = 0.0

        for _ in range(tr_cfg.max_event_steps):
actions = {}
# 只对可决策团队选动作（批量前向，减少 PyTorch 开销）
avail_ids = [tid for tid in range(len(env.team_states)) if env.is_available(tid)]
if avail_ids:
    obs_batch = np.stack([obs[tid] for tid in avail_ids], axis=0).astype(np.float32)
    q_batch = agent.q_values(obs_batch)  # [B, A]

    for i, team_id in enumerate(avail_ids):
        mask = env.action_mask(team_id)
        eps = linear_schedule(tr_cfg.eps_start, tr_cfg.eps_end, global_step, tr_cfg.eps_decay_steps)

        valid_idx = np.where(mask)[0]
        if len(valid_idx) == 0:
            a = env.idle_action()
        else:
            if np.random.rand() < eps:
                a = int(np.random.choice(valid_idx))
            else:
                q = q_batch[i].copy()
                q[~mask.astype(bool)] = -1e9
                a = int(np.argmax(q))

        actions[team_id] = a

            next_obs, reward, done, info = env.step(actions)
            ep_reward += reward

            # 存经验：每个做出动作的团队都存一条
            for team_id, a in actions.items():
                next_mask = env.action_mask(team_id)
                rb.add(
                    obs=obs[team_id],
                    action=a,
                    reward=reward,
                    next_obs=next_obs[team_id],
                    done=done,
                    discount=info["discount"],
                    next_mask=next_mask,
                )
                global_step += 1

                # 训练
                if rb.size >= tr_cfg.start_learning_after and global_step % tr_cfg.train_every == 0:
                    loss = agent.update(rb, tr_cfg.batch_size)
                    losses.append(loss)

            obs = next_obs
            if done:
                break

        # 每个 episode 末保存
        if (ep + 1) % 10 == 0:
            model_path = os.path.join(run_dir, f"model_ep{ep+1}.pt")
            agent.save(model_path)
            try:
                import shutil
                shutil.copyfile(model_path, latest_path)
            except Exception:
                pass

        if (ep + 1) % 5 == 0:
            avg_loss = float(np.mean(losses[-200:])) if len(losses) > 0 else 0.0
            print(f"Episode {ep+1:4d} | reward {ep_reward:10.2f} | time {env.time_min:7.1f} min | avg_loss {avg_loss:.4f}")

    # 最终保存
    final_path = os.path.join(run_dir, "final.pt")
    agent.save(final_path)
    try:
        import shutil
        shutil.copyfile(final_path, latest_path)
    except Exception:
        pass

    print("Saved:", final_path)
    print("Latest:", latest_path)


if __name__ == "__main__":
    main()
