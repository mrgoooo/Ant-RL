import gymnasium as gym
from stable_baselines3 import SAC, PPO
from stable_baselines3.common.callbacks import EvalCallback
from stable_baselines3.common.vec_env import SubprocVecEnv, VecNormalize, DummyVecEnv
import os
from pathlib import Path
from AntGymEnvOpen import AntEnv
import glfw
import time
import numpy as np
from NavigationAlgorithm import NavigationAlgorithm
import threading

def _key_callback(self, window, key, scancode, action, mods):
    
    if action == glfw.PRESS:
        if key == glfw.KEY_R: 
            print("Ręczny reset symulacji...")
            self.reset()
        elif key == glfw.KEY_SPACE: 
            self.reset()


env_id = "Ant-v5"
n_envs = 8

ROOT = Path(__file__).resolve().parents[1]
MODEL_PATH = ROOT / "models" / "ant.xml"

def make_env():
    env = AntEnv(xml_file=str(MODEL_PATH), render_mode=None)
    return env
def train():

    venv = SubprocVecEnv([make_env for _ in range(n_envs)])

    #venv = DummyVecEnv([lambda: venv])

    env = VecNormalize.load("vec_normalize.pkl", venv)


    
    """env = VecNormalize(
        venv, 
        norm_obs=True,       # Normalizuje obserwacje (pozycje, prędkości mrówki)
        norm_reward=True,    # Normalizuje nagrody (kluczowe dla Twojego Value Loss)
        clip_obs=10.0,       # Zapobiega ekstremalnym wartościom w obserwacjach
        clip_reward=10.0,    # Zapobiega ekstremalnym skokom nagrody
        gamma=0.99           # Musi być taki sam jak w parametrach PPO
    )"""
    

    #model = SAC.load("sac_ant_model", env = env)
    

    """   model = PPO(
    "MlpPolicy",
    env,
    learning_rate=1e-4,       # Zmniejszamy (z 3e-4), aby obniżyć clip_fraction i uspokoić naukę
    n_steps=2048,             # To jest OK
    batch_size=1024,           # Zwiększamy (z 64) - przy mrówce mały batch powoduje chaos
    n_epochs=10,              
    gamma=0.99,               
    gae_lambda=0.95,          
    clip_range=0.2,           
    ent_coef=0.005,           # Zmniejszamy nieco (z 0.01) - mrówka i tak ma gigantyczną entropię
    policy_kwargs = dict(
    net_arch=dict(
        pi=[256, 256],      # Aktor (ruch) może zostać taki sam
        vf=[512, 512, 256]  # Krytyk potrzebuje więcej mocy na "zrozumienie" dystansu
    )
),
    verbose=1,
    device="cpu",
    tensorboard_log="./ppo_ant_tensorboard/"        
)  
    """

    model = PPO.load("ppo_ant_model",env=env)
    
    total_timesteps = 2_000_000
    
    print(f"Rozpoczynam trening na {total_timesteps} krokach...")
    model.learn(total_timesteps=total_timesteps, progress_bar=True)

   
    env.save("vec_normalize.pkl")
    model.save("ppo_ant_model")
    print("Model zapisany!")
    env.close()


shared_goal = np.array([3.0, 2.0], dtype=np.float32)

def goal_listener():
    global shared_goal
    while True:
        user_in = input("")
        if user_in.strip():
            try:
                coords = [float(x) for x in user_in.split()]
                if len(coords) == 2:
                    shared_goal = np.array(coords, dtype=np.float32)
                    print(f"\r[SYSTEM] Nowy cel: {shared_goal}")
                else:
                    print("\r[BŁĄD] Podaj dwie liczby!")
            except ValueError:
                print("\r[BŁĄD] Niepoprawny format!")


def run_trained_model():

    thread = threading.Thread(target=goal_listener, daemon=True)
    thread.start()
    
    #env = gym.make(env_id, render_mode="human")
    from AntGymEnvOpen import AntEnv
    env = AntEnv(xml_file=str(MODEL_PATH), render_mode="human",  max_episode_steps=100000)

    venv = DummyVecEnv([lambda: env])

    env = VecNormalize.load("vec_normalize_best_version.pkl", venv)

    env.training = False  
    env.norm_reward = False

    model = PPO.load("ppo_ant_model_best_version",env=env)
    obs = env.reset()
    
    reset_info = env.envs[0]._get_reset_info()

    navigation = NavigationAlgorithm([3,2])   #change start goal position

    try: 
        while True:
            obs = env.reset()
            #print(env._target_x, env._target_y)
            for _ in range(10000):
                navigation.set_goal(shared_goal)
                action, _states = model.predict(obs, deterministic=True)
                obs, reward, done, info = env.step(action)
                
                info = info[0]
                if done == True:
                    print(done)
                
                print()
                #print(f'progress {info["x_position"]}  {info["x_position"]}  {info["reward_progress"]}, health {info["reward_survive"]}, target {info["reward_target"]}, costs {info["costs"]}')
                #print(f'progress {info["reward_progress"]} x {info["x_position"]} y {info["y_position"]} ')
                current_pos = info["x_position"], info["y_position"]
                direction, distance = navigation.get_control(current_pos)
                #env.envs[0]._set_goal(goal)
                #goal = np.array(goal, dtype=np.float32)
                env.envs[0]._set_direction_distance(direction, distance)
                env.envs[0]._set_final_goal(shared_goal)
                current_step = 10
                w =1

                (action[0]**2 + current_step)* w

                env.render()    
                if done:
                    print("reset")
                    obs = env.reset()
    except KeyboardInterrupt:
        print("Stopped (Ctrl+C).")
    finally:
        env.close()
            
    env.close()

if __name__ == "__main__":
    
    #train()
    
    run_trained_model() 