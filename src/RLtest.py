import numpy as np
import mujoco

class PendulumEnv:
    def __init__(self, model_path):
        self.model = mujoco.MjModel.from_xml_path(model_path)
        self.data = mujoco.MjData(self.model)
        self.max_torque = 50.0

    def reset(self):
        self.data.qpos[:] = np.array([0.0])  # start hanging down
        self.data.qvel[:] = np.array([0.0])
        mujoco.mj_forward(self.model, self.data)
        return self._get_obs()

    def _get_obs(self):
        theta = self.data.qpos[0]
        theta_dot = self.data.qvel[0]
        return np.array([theta, theta_dot], dtype=np.float32)

    def step(self, action):
        self.data.ctrl[0] = np.clip(action, -self.max_torque, self.max_torque)
        mujoco.mj_step(self.model, self.data)

        obs = self._get_obs()
        theta, theta_dot = obs

        # Reward: upright = theta ~ pi
        theta_error = (theta - np.pi + np.pi) % (2*np.pi) - np.pi
        reward = -theta_error**2 - 0.1*theta_dot**2 - 0.001*(action**2)

        done = False  # pendulum never “ends”
        return obs, reward, done
