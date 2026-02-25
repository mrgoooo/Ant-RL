# 🐜 Adaptive ANT Navigation using Reinforcement Learning

## 📌 Project Overview

This project focuses on developing locomotion and navigation capabilities for legged robots using **Reinforcement Learning (RL)**.

The work was carried out as a progressive learning pipeline, starting from simple control problems and gradually moving toward complex robotic systems.

The final objective was to build knowledge and tools required to train advanced quadruped robots such as **Unitree GO1**.

---

## 🧭 Learning Path of the Project

To understand reinforcement learning methods and environment design, the project followed a staged development process:

### 🔹 Stage 0 — Learning RL Fundamentals (Pendulum)

The project began with training RL agents on the **Pendulum** control task.

Goals of this stage:
- understand RL training pipelines,
- learn reward design,
- understand state/action spaces,
- implement training workflows,
- gain experience creating and modifying simulation environments.

This stage provided the necessary foundation for more complex robotic control problems.

---

### 🔹 Stage 1 — ANT Locomotion Development

After mastering basic control tasks, the focus shifted to the **ANT robot**.

The robot was trained using various RL algorithms to achieve stable locomotion and directional movement.

#### Objective:
Train the robot to reach target positions located on a circle with radius **r = 1.1**.

The robot learned to:
- move in arbitrary directions,
- stabilize walking behavior,
- reach all points distributed along the circular boundary,
- generalize movement instead of memorizing trajectories.

---

### 🔹 Stage 2 — Dynamic Goal-Based Navigation

Once stable locomotion was achieved, the system was extended with a **higher-level control model**.

The robot receives target positions dynamically during runtime.

#### Capabilities:
- online goal assignment,
- continuous position updates,
- navigation toward arbitrary map locations,
- reaching all available positions within the environment.

---

### 🔹 Stage 3 — Target Platform: GO1 Robot

The long-term goal of the project was to prepare methodologies allowing transfer of learned techniques to a real quadruped robot:

**Target platform:** Unitree GO1

The ANT robot serves as an intermediate step between:
```
Pendulum Control → Simulated Quadruped (ANT) → Real Robot (GO1)
```

This progression allowed gradual scaling of problem complexity while developing robust RL training strategies.

---

## 🧠 Reinforcement Learning Algorithms

Different reinforcement learning algorithms were explored, including:

- PPO — Proximal Policy Optimization
- SAC — Soft Actor-Critic
- TD3 — Twin Delayed Deep Deterministic Policy Gradient

The algorithms were compared in terms of:
- convergence speed,
- stability,
- locomotion quality,
- navigation performance.

---

## 🏗️ System Architecture

```
High-Level Goal Controller
            ↓
RL Locomotion Policy
            ↓
ANT Robot Simulation
```

Components:

- **Simulation Environment** — physics-based robot simulation.
- **RL Policy** — generates joint actions.
- **Goal Controller** — assigns target positions online.
- **Reward Function** — encourages stable goal-directed locomotion.

---

## 🎯 Project Objectives

- Learn RL environment design.
- Train agents on simple control tasks.
- Develop quadruped locomotion.
- Enable real-time navigation.
- Prepare methods transferable to real robots.

---

## 🛠️ Technologies

- Python
- PyTorch
- Stable-Baselines3
- Gymnasium / MuJoCo
- NumPy

---


## 🔮 Future Work

- Transfer learning to Unitree GO1
- Sim-to-real transfer
- Terrain adaptation
- Obstacle avoidance
- Hierarchical reinforcement learning

---


---
### How to Run
1. Navigate to the `src` folder.
2. Open your terminal in that directory.
3. Run the train_ant.py script file.

### Configuration
You can easily modify the robot's target destination. In the source code, locate the following line:

```python
navigation = NavigationAlgorithm([3, 2])
```

## 👤 Authors

**Maciej Matias Christos Giotas**

---

## 📄 License

This project was developed for educational and research purposes.