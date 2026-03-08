import gymnasium
from gymnasium import spaces
import numpy as np
import mujoco
import mujoco.viewer
from gymnasium.utils import EzPickle

class AntGymEnv(gymnasium.Env, EzPickle):
   
    def __init__(self, model_path: str,
                max_steps: int = 200,
                render_mode: str = "human"):
        
        EzPickle.__init__(
            self,
            max_steps,
            render_mode,
        )

        self.model = mujoco.MjModel.from_xml_path(model_path)
        self.data = mujoco.MjData(self.model)
        self.render_mode = render_mode
        self.viewer = None  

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

        self.joint_ranges_deg = {
            # Biodra (Hips) - wszystkie mają zakres od -30 do 30 stopni
            "hip_1": (-30, 30),
            "hip_2": (-30, 30),
            "hip_3": (-30, 30),
            "hip_4": (-30, 30),
            
            # Kostki (Ankles) - uwaga na różnice w znakach!
            "ankle_1": (30, 70),   # Front Left
            "ankle_2": (-70, -30), # Front Right
            "ankle_3": (-70, -30), # Back Left
            "ankle_4": (30, 70)    # Back Right
        }

        # Automatyczne przeliczenie na radiany (do użytku wewnątrz MuJoCo)
        self.joint_ranges_rad = {
            name: (np.radians(low), np.radians(high)) 
            for name, (low, high) in self.joint_ranges_deg.items()
        }

        obs_num = 108
        obs_low = np.full((obs_num,), -np.inf, dtype=np.float32)
        obs_high = np.full((obs_num,), np.inf, dtype=np.float32)

        self.observation_space = spaces.Box(low=obs_low, high=obs_high, shape=(obs_num,), dtype=np.float32)
        self.action_space = spaces.Box(low=-1.0, high=1.0, shape=(8,), dtype=np.float32)

        # Episode control
        self.max_steps = max_steps
        self.current_step = 0
        
        # Reward & termination config (tune as needed)
        self.goal_reward_coeff = 10.0
        self.ctrl_cost_coeff = 0.5
        self.contact_cost_coeff = 0.001
        self.survive_reward = 1
        self.fall_penalty = -100.0
        self.frame_skip = 5

        # Behavior flags
        self.normalize_rewards = False
        self.reward_scale = 1.0

        # Internal state
        self.current_action = np.zeros(8, dtype=np.float32)
        self.previous_distance = None
        self.goal_position = np.array([0.0, 0.0, 0.0], dtype=np.float32)

        self.previous_position = None

    def contact_forces(self):
        raw_contact_forces = self.data.cfrc_ext
        contact_force_range: tuple[float, float] = (-1.0, 1.0)
        min_value, max_value = contact_force_range
        contact_forces = np.clip(raw_contact_forces, min_value, max_value)
        contact_forces = contact_forces[1:].flatten()

        return contact_forces
    
        
    def foot_contacts(self):
        contacts = np.zeros(4)

        contact_geoms = self.data.contact.geom2
        for geom in contact_geoms:
            if geom == 4:
                contacts[0] = 1
            if geom == 7:
                contacts[1] = 1
            if geom == 10:
                contacts[2] = 1
            if geom == 13:
                contacts[3] = 1
        return contacts
    
   
    def _get_obs(self):
        # Torso
        torso_xpos = self.data.body("torso").xpos  # (3,)
        torso_zpos = np.array([self.data.body("torso").xpos[2]])
        torso_quat = self.data.body("torso").xquat  # (4,)
        torso_cvel = self.data.body("torso").cvel  # (6,)
        
        foot_contacts= self.foot_contacts()

        contacts = self.contact_forces()
        # Joints
        qpos = np.concatenate([self.data.joint(name).qpos for name in self.joint_names])
        qvel = np.concatenate([self.data.joint(name).qvel for name in self.joint_names])

        # Relative goal (dx, dy)
        dx = float(self.goal_position[0] - torso_xpos[0])
        dy = float(self.goal_position[1] - torso_xpos[1])

        obs = np.concatenate(
            (contacts, foot_contacts, torso_quat, torso_cvel, qpos, qvel)
        ).astype(np.float32)

        return obs

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)

        # Reset simulation state
        mujoco.mj_resetData(self.model, self.data)

        torso_idx = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, "torso")

        self.data.joint('root').qpos[2]= 1.0  

        # Randomize initial positions of joints


        print(self.data.joint('hip_2').qpos)

        for joint_name, (low, high) in self.joint_ranges_rad.items():
            self.data.joint(joint_name).qpos[0] = self.np_random.uniform(low, high)

        tilt_deg = self.np_random.uniform(-15, 15)
        alpha = np.radians(tilt_deg)

        w = np.cos(alpha / 2)
        x = np.sin(alpha / 2)
        y = 0.0
        z = 0.0

        self.data.joint('root').qpos[3:7] = [w, x, y, z]
            
        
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
        self.previous_position = torso_xpos[:2]

        self.previous_distance = float(np.linalg.norm(self.goal_position[:2] - torso_xpos[:2]))

        self.current_step = 0
        self.current_action = np.zeros(8, dtype=np.float32)

        return self._get_obs(), {}

    def step(self, action):
        action = np.asarray(action, dtype=np.float32)
        action = np.clip(action, self.action_space.low, self.action_space.high)
        self.data.ctrl[:] = action

        # Step the simulator self.frame_skip

        for _ in range(self.frame_skip):
            mujoco.mj_step(self.model, self.data)

        obs = self._get_obs()

        # Torso pos and linear velocity
        torso_xpos = self.data.body("torso").xpos
        torso_cvel = self.data.body("torso").cvel
        torso_linvel = np.array(torso_cvel[:3], dtype=np.float32)

        current_position = torso_xpos[:2]
        
        p1 = np.array(current_position)
        p2 = np.array([self.previous_position])

        distance = np.linalg.norm(p1 - p2)

        dx = current_position[0] - self.previous_position[0]
        
        self.previous_position = np.copy(current_position)

        # Control cost
        ctrl_cost = float(self.ctrl_cost_coeff * np.sum(np.square(action)))

        # Contact cost (penalize large contact forces)
        contact_forces = np.asarray(self.contact_forces()).ravel()
        contact_cost = np.sum(
            np.square(contact_forces)
        )

        # Aggregate reward
        reward = 80*dx + self.survive_reward - self.ctrl_cost_coeff*ctrl_cost - self.contact_cost_coeff*ctrl_cost
        
        # Check terminal conditions
        fallen = bool(torso_xpos[2] < 0.3)

        terminated = False
        truncated = False

        if fallen:
            reward = float(self.fall_penalty)
            terminated = True

        self.current_step += 1
        self.current_action = action.copy()

        if self.current_step >= self.max_steps:
            truncated = True

        info = {
            "dx": float(40*dx),
            "ctrl_cost": self.ctrl_cost_coeff * float(ctrl_cost),
            "contact_cost": self.contact_cost_coeff * float(contact_cost),
            "fallen": fallen
        }

        return obs, float(reward), terminated, truncated, info

    def seed(self, seed=None):
        self.np_random, seed = gymnasium.utils.seeding.np_random(seed)
        return [seed]

    def render(self):
        if self.render_mode is None:
            # headless mode 
            return

        elif self.render_mode == "human":
            if self.viewer is None:
                 self.viewer = mujoco.viewer.launch_passive(self.model, self.data)
            self.viewer.sync()

        elif self.render_mode == "rgb_array":
            # zwracamy dummy array, np. do nagrywania lub testów
            return np.zeros((480, 640, 3), dtype=np.uint8)