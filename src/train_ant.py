import gymnasium as gym
from stable_baselines3 import SAC, PPO
from stable_baselines3.common.callbacks import EvalCallback
from stable_baselines3.common.vec_env import SubprocVecEnv, VecNormalize, DummyVecEnv
import os
from pathlib import Path
from AntGymEnvOpen import AntEnv
import glfw

def _key_callback(self, window, key, scancode, action, mods):
    # Sprawdzamy czy klawisz został naciśnięty (action == GLFW_PRESS)
    if action == glfw.PRESS:
        if key == glfw.KEY_R: # Klawisz 'R' jak Reset
            print("Ręczny reset symulacji...")
            self.reset()
        elif key == glfw.KEY_SPACE: # Możesz też użyć spacji
            self.reset()


# 1. Konfiguracja środowiska
env_id = "Ant-v5"
n_envs = 8

ROOT = Path(__file__).resolve().parents[1]
MODEL_PATH = ROOT / "models" / "ant.xml"

def make_env():
    env = AntEnv(xml_file=str(MODEL_PATH), render_mode=None)
    return env
def train():

    venv = SubprocVecEnv([make_env for _ in range(n_envs)])

   # venv = DummyVecEnv([lambda: venv])

    #env = VecNormalize.load("vec_normalize.pkl", venv)

# 2. Nakładasz normalizację
    
    env = VecNormalize(
        venv, 
        norm_obs=True,       # Normalizuje obserwacje (pozycje, prędkości mrówki)
        norm_reward=True,    # Normalizuje nagrody (kluczowe dla Twojego Value Loss)
        clip_obs=10.0,       # Zapobiega ekstremalnym wartościom w obserwacjach
        clip_reward=10.0,    # Zapobiega ekstremalnym skokom nagrody
        gamma=0.99           # Musi być taki sam jak w parametrach PPO
    )
    # 2. Definicja modelu (SAC jest świetny dla Anta)
    # Wybieramy architekturę sieci MlpPolicy (standard dla wektorów stanów)
    #model = SAC.load("sac_ant_model", env = env)
    

    
    model = PPO(
    "MlpPolicy",
    env,
    learning_rate=1e-4,       # Zmniejszamy (z 3e-4), aby obniżyć clip_fraction i uspokoić naukę
    n_steps=2048,             # To jest OK
    batch_size=512,           # Zwiększamy (z 64) - przy mrówce mały batch powoduje chaos
    n_epochs=10,              
    gamma=0.99,               
    gae_lambda=0.95,          
    clip_range=0.2,           
    ent_coef=0.005,           # Zmniejszamy nieco (z 0.01) - mrówka i tak ma gigantyczną entropię
    policy_kwargs = dict(
    net_arch=dict(
        pi=[256, 256],      # Aktor (ruch) może zostać taki sam
        vf=[512, 512, 512]  # Krytyk potrzebuje więcej mocy na "zrozumienie" dystansu
    )
),
    verbose=1,
    device="cpu"              
)   
    #model = PPO.load("ppo_ant_model",env=env)
    
    # 3. Trening
    # Ant wymaga sporo czasu - 1 milion kroków to absolutne minimum dla sensownego chodu
    total_timesteps = 1_000_000
    
    print(f"Rozpoczynam trening na {total_timesteps} krokach...")
    model.learn(total_timesteps=total_timesteps, progress_bar=True)

    # 4. Zapisanie modelu
    env.save("vec_normalize.pkl")
    model.save("ppo_ant_model")
    print("Model zapisany!")
    env.close()

def run_trained_model():
    # Tworzymy środowisko z renderowaniem
    #env = gym.make(env_id, render_mode="human")
    from AntGymEnvOpen import AntEnv
    env = AntEnv(xml_file=str(MODEL_PATH), render_mode="human")

    venv = DummyVecEnv([lambda: env])

    env = VecNormalize.load("vec_normalize.pkl", venv)

    env.training = False  
    env.norm_reward = False

    # Ładujemy wytrenowany model
    model = PPO.load("ppo_ant_model",env=env)
    check_pos = 60
    obs = env.reset()
    print(type(env.envs[0]))
    print(env.envs[0]._get_reset_info())
    reset_info = env.envs[0]._get_reset_info()

    x_pos, y_pos = reset_info["x_position"], reset_info["y_position"]

    while True:
        obs = env.reset()
        #print(env._target_x, env._target_y)
        for _ in range(100):
            
            # Predict zwraca akcję na podstawie obserwacji
            action, _states = model.predict(obs, deterministic=True)
            obs, reward, done, info = env.step(action)
            if check_pos > 0:
                #print(f'pozycja {info["x_position"] } nagroda {info["reward_target"]}  distance {info["distance"]} ')
                #print(f"progress {info["reward_progress"]}, health {info["reward_survive"]}, target {info["reward_target"]}, costs {info["costs"]} z {info["z"]}")
                pass
            
            env.render()    
            if done:
                print("reset")
                obs = env.reset()
            #print(_)

    
    env.close()

if __name__ == "__main__":
    # Najpierw trenujemy (możesz zakomentować po pierwszym razie)
    #train()
    
    # Potem uruchamiamy podgląd
    run_trained_model() 