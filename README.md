# MARL Urban Disaster Recovery (Minimal Runnable Starter)

一个**可运行**的多团队协同灾后城市基础设施应急恢复调度“最小项目骨架”，用于你后续逐步扩展成毕业设计代码库。

## 你将得到什么
- 基于 **OSMnx** 下载真实路网（默认：青岛市黄岛区 *长江路街道* 附近）
- 5 个维修团队（agent）：road / power / water / telecom / gas
- 环境：地震造成若干“基础设施抢修任务点”，智能体需要选择 **去哪里修**，环境根据路网计算 **走哪条路径**（最短路）
- 简易 MARL：**参数共享 DQN（共享一套网络）** + 动作 mask（不可修/已修/不适配会被屏蔽）
- 训练与评估脚本：训练后能输出每个团队的任务序列、路径长度、完成时间等（决策支持雏形）

> 说明：这是“最小可跑通”版本，便于你在此基础上逐步加入更真实的数学约束、协同机制、需求不确定性、资源竞争等。

---

## 环境准备（Python 3.12 / conda / PyCharm）
推荐用 conda-forge 安装 OSMnx（更省心）：

```bash
conda create -n marl_recovery_py312 python=3.12 -y
conda activate marl_recovery_py312
conda install -c conda-forge osmnx=2.0.7 -y
pip install -r requirements.txt
```

> 如果你网络环境导致 OSM 数据拉取慢/失败：可先用 `graph_cache/` 的缓存机制（脚本会自动缓存 graphml）。

---

## 快速开始
### 1) 训练
```bash
python train.py --episodes 80 --use_osm 1
```

### 2) 评估（输出调度方案）
```bash
python evaluate.py --model outputs/latest.pt --use_osm 1
```

输出会写到：
- `outputs/`：训练日志、模型、评估的 schedule.csv
- `graph_cache/`：缓存下载的路网图（graphml）

---

## 你后续可扩展的方向（建议）
- 任务类型从“节点任务”扩展为“边任务”（道路断裂/阻断）
- 维修协同：多团队联合可缩短修复时间（目前实现了冲突惩罚，你可改成协同加速）
- 需求不确定性：任务生成分布、发现机制（探索/信息共享）
- 目标函数与约束更贴近论文：例如最小化加权功能损失、关键设施优先、资源/材料约束、道路通行能力动态恢复等
- 算法：从共享 DQN 过渡到 MAPPO / QMIX / MADDPG（可用 PettingZoo / RLlib）

