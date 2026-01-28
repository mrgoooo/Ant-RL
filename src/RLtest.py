# pendulum_sb3.py
import gymnasium as gym
from gymnasium import spaces
import numpy as np
import mujoco
import mujoco.viewer
from pathlib import Path

from stable_baselines3 import SAC
from stable_baselines3.common.callbacks import ProgressBarCallback
from stable_baselines3.common.env_checker import check_env
from stable_baselines3.common.vec_env import DummyVecEnv

# -----------------------------
# MuJoCo Pendulum Environment
# -----------------------------
class PendulumEnv(gym.Env):
    metadata = {"render_modes": ["human"], "render_fps": 60}

    def __init__(self, xml_path):
        super().__init__()
        self.model = mujoco.MjModel.from_xml_path(str(xml_path))
        self.data = mujoco.MjData(self.model)
        self.max_torque = 50.0

        # Gym spaces
        self.observation_space = spaces.Box(
            low=np.array([-np.pi, -10.0], dtype=np.float32),
            high=np.array([np.pi, 10.0], dtype=np.float32)
        )
        self.action_space = spaces.Box(
            low=-self.max_torque,
            high=self.max_torque,
            shape=(1,),
            dtype=np.float32
        )

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        self.data.qpos[:] = [0.0]  # start hanging
        self.data.qvel[:] = [0.0]
        mujoco.mj_forward(self.model, self.data)
        obs = self._get_obs()
        info = {}
        return obs, info

    def _get_obs(self):
        theta = self.data.qpos[0]
        theta_dot = self.data.qvel[0]
        return np.array([theta, theta_dot], dtype=np.float32)

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        self.data.qpos[:] = 0.0
        self.data.qvel[:] = 0.0
        mujoco.mj_forward(self.model, self.data)
        self.current_step = 0

        theta = self.data.qpos[0]
        theta_dot = self.data.qvel[0]
        obs = np.array([np.cos(theta), np.sin(theta), theta_dot], dtype=np.float32)
        return obs, {}

    def step(self, action):
        # Extract scalar from array
        self.data.ctrl[0] = np.clip(action[0], -self.max_torque, self.max_torque)
        mujoco.mj_step(self.model, self.data)

        obs = self._get_obs()
        theta, theta_dot = obs
        theta_error = (theta - np.pi + np.pi) % (2*np.pi) - np.pi
        reward = float(np.cos(theta_error) - 0.1 * theta_dot**2 - 0.001 * (action[0]**2))

        #reward = -float(theta_error**2 - 0.1 * theta_dot**2 - 0.001 * (action[0]**2))

        terminated = False
        truncated = False
        info = {}
        return obs, reward, terminated, truncated, info


# -----------------------------
# Train RL agent
# -----------------------------
def train_agent():
    ROOT = Path(__file__).resolve().parent.parent
    MODEL_PATH = ROOT / "models" / "pendulum.xml"  # your MuJoCo XML

    env = PendulumEnv(MODEL_PATH)
    check_env(env)  # optional, checks Gym compatibility

    vec_env = DummyVecEnv([lambda: env])

    # Use SAC (Soft Actor-Critic)
    model = SAC("MlpPolicy", vec_env, verbose=1, learning_rate=1e-3, buffer_size=50000)
    model.learn(total_timesteps = 100_000, progress_bar=True)

    # Save the trained model
    model.save("pendulum_sac_model")
    print("Model trained and saved.")

    # Test the trained model with real-time viewer
    obs, _ = env.reset()
    with mujoco.viewer.launch_passive(env.model, env.data) as viewer:
        while True:
            action, _states = model.predict(obs, deterministic=True)
            obs, reward, terminated, truncated, _ = env.step(action)
            viewer.sync()

if __name__ == "__main__":
    train_agent()
