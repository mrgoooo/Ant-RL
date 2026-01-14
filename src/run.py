from pathlib import Path
import mujoco
import mujoco.viewer

ROOT = Path(__file__).resolve().parents[1]
MODEL = ROOT / "models" / "go1.xml" # Comment

model = mujoco.MjModel.from_xml_path(str(MODEL))
data = mujoco.MjData(model)

with mujoco.viewer.launch_passive(model, data):
    while True:
        mujoco.mj_step(model, data)
