from pathlib import Path
import mujoco
import mujoco.viewer
import time
import math

ROOT = Path(__file__).resolve().parents[1]
MODEL_PATH = ROOT / "models" / "test.xml"  # zmieniłem nazwę na MODEL_PATH

model = mujoco.MjModel.from_xml_path(str(MODEL_PATH))
data = mujoco.MjData(model)

with mujoco.viewer.launch_passive(model, data) as viewer:
    start = time.time()

    while viewer.is_running():
        t = time.time() - start

        # Proste sterowanie: sinus na silnik
        data.ctrl[0] = 1.5 * math.sin(2 * t)

        mujoco.mj_step(model, data)
        viewer.sync()

