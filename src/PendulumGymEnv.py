import gymnasium
from gymnasium import spaces
import numpy as np
import mujoco

class PendulumGymEnv(gymnasium.Env):
    def __init__(self, model_path, max_steps=800, change_action_penalty=True):
        super().__init__()
        self.model = mujoco.MjModel.from_xml_path(model_path)
        self.data = mujoco.MjData(self.model)
        self.max_torque = 10.0
        self.current_theta_normalized = 0.0
        self.current_action = 0.0
        self.change_action_penalty = change_action_penalty

        low = np.array([-1.0, -1.0, -8.0], dtype=np.float32)
        high = np.array([1.0, 1.0, 8.0], dtype=np.float32)

        self.observation_space = spaces.Box(low=low, high=high, shape=(3,), dtype=np.float32)
        self.action_space = spaces.Box(low=-1.0, high=1.0, shape=(1,), dtype=np.float32)

        self.max_steps = max_steps
        self.current_step = 0

    def _get_obs(self):
        theta = self.data.qpos[0]
        theta_dot = self.data.qvel[0]
        return np.array([theta, theta_dot], dtype=np.float32)

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        high_theta = np.pi
        random_theta = self.np_random.uniform(low=-high_theta, high=high_theta)
        random_vel = self.np_random.uniform(low=0.5, high=0.5)
        self.data.qpos[:] = random_theta
        self.data.qvel[:] = random_vel
        mujoco.mj_forward(self.model, self.data)
        self.current_step = 0

        theta = self.data.qpos[0]
        theta_dot = self.data.qvel[0]
        obs = np.array([np.cos(theta), np.sin(theta), theta_dot], dtype=np.float32)
        return obs, {}

    def step(self, action):
        self.data.ctrl[0] = float(np.clip(action[0] * self.max_torque, -self.max_torque, self.max_torque))
        mujoco.mj_step(self.model, self.data)
        
        # bottom position is equal 0 in rad
        theta_raw = self.data.qpos[0]
        theta_dot = self.data.qvel[0]
        
        theta_normalized = ((theta_raw + 2*np.pi) % (2 * np.pi)) - np.pi
        self.current_theta_normalized = theta_normalized

        if self.change_action_penalty:
            reward = -(2*theta_normalized**2 + 0.01*theta_dot**2 + 0.001 * (action[0]**2) + 0.1*(action[0]-self.current_action)**2)
        else:
            reward = -(theta_normalized**2 + 0.01*theta_dot**2 + 0.001 * (action[0]**2))

        # abs(theta_normalized) < 0.1:
            #reward += 4.0 

        obs = np.array([
            np.cos(theta_normalized), 
            np.sin(theta_normalized), 
            theta_dot
        ], dtype=np.float32)

        
        self.current_step += 1
        self.current_action = action[0]
        terminated = False
        truncated = self.current_step >= 500 

        return obs, reward, terminated, truncated, {}