import gymnasium
from gymnasium import spaces
import numpy as np
import mujoco

class AntGymEnv(gymnasium.Env):
    def __init__(self, model_path, max_steps=1000):
        super().__init__()
        self.model = mujoco.MjModel.from_xml_path(model_path)
        self.data = mujoco.MjData(self.model)
        
        # Joint names for ant: 4 hip joints + 4 ankle joints
        self.joint_names = ["hip_1", "ankle_1", "hip_2", "ankle_2", "hip_3", "ankle_3", "hip_4", "ankle_4"]
        
        # Observation: torso pos(3) + torso quat(4) + torso vel(6) + qpos(8) + qvel(8) = 29
        obs_low = np.full((31,), -np.inf, dtype=np.float32)
        obs_high = np.full((31,), np.inf, dtype=np.float32)
        
        self.observation_space = spaces.Box(low=obs_low, high=obs_high, shape=(31,), dtype=np.float32)
        self.action_space = spaces.Box(low=-1.0, high=1.0, shape=(8,), dtype=np.float32)

        self.max_steps = max_steps
        self.current_step = 0
        self.current_action = np.zeros(8)
        self.previous_distance = 0.0
        self.goal_position = [0,0]

    
    def _get_obs(self):
        # Get joint positions and velocities for all 8 joints
        qpos = np.concatenate([self.data.joint(name).qpos for name in self.joint_names])
        qvel = np.concatenate([self.data.joint(name).qvel for name in self.joint_names])

        # Torso state
        torso_xpos = self.data.body("torso").xpos  # 3D position
        torso_quat = self.data.body("torso").xquat  # 4D quaternion (orientation)
        torso_vel = self.data.body("torso").cvel   # 6D velocity (3 linear, 3 angular)
        
        dx = self.goal_position[0] - torso_xpos[0]
        dy = self.goal_position[1] - torso_xpos[1]

        # Combine all into single observation vector
        observation = np.concatenate([
            [dx],
            [dy],
            torso_xpos,    # 3
            torso_quat,    # 4
            torso_vel,     # 6
            qpos,          # 8
            qvel,          # 8
        ])

        return observation.astype(np.float32)
        
    
    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        
        # Initialize with small random values
        self.data.qpos[:] = 0
        self.data.qpos[2] = 2
        self.data.qvel[:] = 0
        
        mujoco.mj_forward(self.model, self.data)
        self.current_step = 0
        self.current_action = np.zeros(8)

        new_pos = np.array([np.random.uniform(-10,10),
                        np.random.uniform(-10,10),
                        0.05])  # wysokość celu
        

        # Zmiana współrzędnych znacznika
        goal_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_SITE, "goal")
        self.data.site_xpos[goal_id]  # zwraca [x, y, z]

        #new_pos = np.array([1,1,0])  # wysokość celu
        self.model.site_pos[goal_id] = new_pos

        # Aktualizacja celu w klasie (jeśli potrzebujesz do logiki)
        self.goal_position = new_pos

        # Przeliczenie pozycji w świecie
        mujoco.mj_forward(self.model, self.data)

    
        self.goal_position = new_pos

        # Initialize previous_distance so the first step's goal reward is correct
        torso_xpos = self.data.body("torso").xpos
        goal_xy = np.array(new_pos)[:2]
        self.previous_distance = np.linalg.norm(goal_xy - torso_xpos[:2])

        return self._get_obs(), {}

    def step(self, action):
        # Ensure action is within bounds
        action = np.clip(action, -1.0, 1.0)
        self.data.ctrl[:] = action
        
        # Step simulation
        mujoco.mj_step(self.model, self.data)
        
        # Get observation
        obs = self._get_obs()
        
        # Robot position and velocity
        torso_xpos = self.data.body("torso").xpos       # (x, y, z)
        torso_vel = self.data.body("torso").cvel[:3]    # Linear velocity (vx, vy, vz)
        
        # ----------------------------
        # Check if robot has fallen
        min_height = 0.2  # jeśli torso spadnie poniżej 0.2, uznajemy, że przewrócony
        fallen = torso_xpos[2] < min_height
        
        # ----------------------------
        # Reward for movement in direction of goal (XY only)
        goal_pos = np.array(self.goal_position)
        direction_vector = goal_pos[:2] - torso_xpos[:2]          # Wektor do celu
        distance_to_goal = np.linalg.norm(direction_vector)      # Odległość XY
        
        if distance_to_goal > 0:
            direction_unit = direction_vector / distance_to_goal # Wektor jednostkowy
        else:
            direction_unit = np.zeros(2)
        
        velocity_vector = torso_vel[:2]                          # Prędkość XY
        movement_reward = np.dot(velocity_vector, direction_unit) # Nagroda za ruch w stronę celu
        
        # Nagroda dodatkowa za bycie blisko celu
        progress = self.previous_distance - distance_to_goal
        goal_reward = 5.0 * progress
        self.previous_distance = distance_to_goal
        
        # ----------------------------
        # Penalize action magnitude and changes
        action_penalty = 0.01 * np.sum(np.square(action))
        action_change_penalty = 0.001 * np.sum(np.square(action - self.current_action))
        
        # ----------------------------
        # Total reward
        reward = movement_reward + goal_reward - action_penalty - action_change_penalty
        
        # Jeśli robot przewrócony → zakończ epizod i daj karę
        if fallen:
            reward = -5.0  # mocna kara za przewrócenie
            terminated = True
        else:
            terminated = False

        # Update step counter and current action
        self.current_step += 1
        self.current_action = action.copy()
        
        truncated = self.current_step >= self.max_steps
        
        # Info dictionary for monitoring
        info = {
            "movement_reward": movement_reward,
            "goal_reward": goal_reward,
            "action_penalty": action_penalty,
            "action_change_penalty": action_change_penalty,
            "distance_to_goal": distance_to_goal,
            "fallen": fallen
        }
        
        return obs, reward, terminated, truncated, info
        
