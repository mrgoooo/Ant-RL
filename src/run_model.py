%load_ext autoreload
%autoreload 2

import numpy as np
import gymnasium as gym
import mujoco
from stable_baselines3 import PPO
from mujoco.viewer import launch_passive    

from pathlib import Path
import matplotlib.pyplot as plt
import time
from mujoco import Renderer


ROOT = Path.cwd().resolve().parents[0]
MODEL_PATH = ROOT / "models" / "pendulum.xml" #chose env
log_dir = "./logs/"
Path(log_dir).mkdir(parents=True, exist_ok=True)

env = PendulumGymEnv(model_path=str(MODEL_PATH)) #chose model

obs, _ = env.reset()
timesteps = 0

#model = PPO.load("ppo_pendulum_model.zip")
with mujoco.viewer.launch_passive(env.model, env.data) as viewer:
    dt = 0.01 
    last_time = -1
    steps = 5
    while viewer.is_running():

        if env.data.time < last_time:
            high_theta = np.pi
            random_theta = env.np_random.uniform(low=-high_theta, high=high_theta)
            env.data.qpos[:] = random_theta

        last_time = env.data.time
        steps -= 1
        if steps == 0:
            action, _ = model.predict(obs, deterministic=True)
            steps = 2

        #print(action)
        print(env.data.time)
        
        obs, reward, terminated, truncated, info = env.step(action)
        #print(env.data.ctrl[0])
        #print(obs[0])
        timesteps += 1
        #print(env.data.qpos[0])
        #print(env.current_theta_normalized)
        #print(env.data.qvel[0])
        viewer.sync()
        #print(f"{reward} to jest reward")
        time.sleep(dt)


