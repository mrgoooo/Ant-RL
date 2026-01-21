from pathlib import Path
import mujoco
import mujoco.viewer
import time

ROOT = Path(__file__).resolve().parents[1]
MODEL_PATH = ROOT / "models" / "pendulum.xml"

model = mujoco.MjModel.from_xml_path(str(MODEL_PATH))
data = mujoco.MjData(model)


with mujoco.viewer.launch_passive(model, data) as viewer:
    dt = 0.01 

    while viewer.is_running():

        mujoco.mj_step(model, data)

        viewer.sync()

        time.sleep(dt)


