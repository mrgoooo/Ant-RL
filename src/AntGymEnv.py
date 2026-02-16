import gymnasium
from gymnasium import spaces
import numpy as np
import mujoco


class AntGymEnv(gymnasium.Env):
    """MuJoCo Ant environment modified to train an agent to move to a goal (x,y).

    Observation: [dx, dy, torso_x,y,z, torso_quat(4), torso_cvel(6), qpos(8), qvel(8)] -> 31
    Action: 8 continuous controls in [-1,1]

    Reward components:
    - goal_reward: progress toward goal in XY (positive when distance decreases)
    - ctrl_cost: penalty for large actions
    - contact_cost: penalty for large contact forces
    - survive_reward: optional small living reward
    - fall_penalty: penalty applied on fall/termination
    """

    def __init__(self, model_path: str, max_steps: int = 1000):
        super().__init__()
        self.model = mujoco.MjModel.from_xml_path(model_path)
        self.data = mujoco.MjData(self.model)

        # Joint names for ant (ordered) - must match model
        self.joint_names = [
            "hip_1",
            "ankle_1",
            "hip_2",
            "ankle_2",
            "hip_3",
            "ankle_3",
            "hip_4",
            "ankle_4",
        ]

        # Observation: dx, dy + torso pos(3) + torso quat(4) + torso vel(6) + qpos(8) + qvel(8)
        obs_low = np.full((105,), -np.inf, dtype=np.float32)
        obs_high = np.full((105,), np.inf, dtype=np.float32)

        self.observation_space = spaces.Box(low=obs_low, high=obs_high, shape=(105,), dtype=np.float32)
        self.action_space = spaces.Box(low=-1.0, high=1.0, shape=(8,), dtype=np.float32)

        # Episode control
        self.max_steps = max_steps
        self.current_step = 0

        # Reward & termination config (tune as needed)
        self.goal_reward_coeff = 10.0
        self.ctrl_cost_coeff = 0.0001
        self.contact_cost_coeff = 0.0001
        self.survive_reward = 0.05
        self.fall_penalty = -10.0
        self.goal_radius = 0.5
        self.frame_skip = 5

        # Behavior flags
        self.normalize_rewards = False
        self.reward_scale = 1.0

        # Internal state
        self.current_action = np.zeros(8, dtype=np.float32)
        self.previous_distance = None
        self.goal_position = np.array([0.0, 0.0, 0.0], dtype=np.float32)
        

    def _get_obs(self):
        # Torso
        torso_xpos = self.data.body("torso").xpos  # (3,)
        torso_quat = self.data.body("torso").xquat  # (4,)
        torso_cvel = self.data.body("torso").cvel  # (6,)

        # Joints
        qpos = np.concatenate([self.data.joint(name).qpos for name in self.joint_names])
        qvel = np.concatenate([self.data.joint(name).qvel for name in self.joint_names])

        # Relative goal (dx, dy)
        dx = float(self.goal_position[0] - torso_xpos[0])
        dy = float(self.goal_position[1] - torso_xpos[1])

        obs = np.concatenate(
            ([dx, dy], torso_xpos, torso_quat, torso_cvel, qpos, qvel)
        ).astype(np.float32)

        return obs

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)

        # Reset simulation state
        mujoco.mj_resetData(self.model, self.data)

        self.data.qpos[2] = 0.5
        # Randomize goal in XY plane (tunable range)
        gx = float(self.np_random.uniform(-5.0, 5.0))
        gy = float(self.np_random.uniform(-5.0, 5.0))
        gz = 0.0
        self.goal_position = np.array([gx, gy, gz], dtype=np.float32)

        # If model has a site named "goal", place it for visualization
        try:
            goal_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_SITE, "goal")
            self.model.site_pos[goal_id] = self.goal_position
        except Exception:
            # ignore if site not present
            pass

        mujoco.mj_forward(self.model, self.data)

        # initialize previous distance
        torso_xpos = self.data.body("torso").xpos
        self.previous_distance = float(np.linalg.norm(self.goal_position[:2] - torso_xpos[:2]))

        self.current_step = 0
        self.current_action = np.zeros(8, dtype=np.float32)

        return self._get_obs(), {}

    def step(self, action):
        action = np.asarray(action, dtype=np.float32)
        action = np.clip(action, self.action_space.low, self.action_space.high)
        self.data.ctrl[:] = action

        # Step the simulator

        for _ in range(self.frame_skip):
            mujoco.mj_step(self.model, self.data)

        obs = self._get_obs()

        # Torso pos and linear velocity
        torso_xpos = self.data.body("torso").xpos
        torso_cvel = self.data.body("torso").cvel
        torso_linvel = np.array(torso_cvel[:3], dtype=np.float32)

        # Compute distance to goal in XY
        goal_xy = self.goal_position[:2]
        pos_xy = np.array(torso_xpos[:2], dtype=np.float32)
        distance = float(np.linalg.norm(goal_xy - pos_xy))

        # Progress-based goal reward
        progress = float(self.previous_distance - distance)
        goal_reward = self.goal_reward_coeff * progress
        self.previous_distance = distance

        # Control cost
        ctrl_cost = float(self.ctrl_cost_coeff * np.sum(np.square(action)))

        # Contact cost (penalize large contact forces)
        contact_forces = np.asarray(self.data.cfrc_ext).ravel()
        contact_cost = float(self.contact_cost_coeff * np.sum(np.square(np.clip(contact_forces, -1.0, 1.0))))

        # Aggregate reward
        reward = goal_reward + self.survive_reward - ctrl_cost - contact_cost

        if self.normalize_rewards and self.reward_scale != 1.0:
            reward = float(reward * float(self.reward_scale))

        # Check terminal conditions
        fallen = bool(torso_xpos[2] < 0.2)
        reached = bool(distance <= self.goal_radius)

        terminated = False
        truncated = False

        if fallen:
            reward = float(self.fall_penalty)
            terminated = True

        if reached:
            # Give a small bonus for reaching the goal and terminate
            reward = float(reward + 50.0)
            terminated = True

        self.current_step += 1
        self.current_action = action.copy()

        if self.current_step >= self.max_steps:
            truncated = True

        info = {
            "goal_reward": float(goal_reward),
            "ctrl_cost": float(ctrl_cost),
            "contact_cost": float(contact_cost),
            "distance": float(distance),
            "fallen": fallen,
            "reached": reached,
        }

        return obs, float(reward), terminated, truncated, info

    def seed(self, seed=None):
        self.np_random, seed = gymnasium.utils.seeding.np_random(seed)
        return [seed]

    def render(self):
        # Rely on external viewer / mujoco rendering if needed; not implemented here.
        return None
