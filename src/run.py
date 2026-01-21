from pathlib import Path
import mujoco
import mujoco.viewer
import time

ROOT = Path(__file__).resolve().parents[1]
MODEL_PATH = ROOT / "models" / "test.xml"

model = mujoco.MjModel.from_xml_path(str(MODEL_PATH))
data = mujoco.MjData(model)

# uruchomienie viewer w trybie pasywnym
with mujoco.viewer.launch_passive(model, data) as viewer:
    dt = 0.01  # czas między krokami wizualizacji

    while viewer.is_running():
        # NIE nadpisuj data.ctrl[:] = 0.0
        # Jeśli chcesz sterować Pythonem, ustaw konkretny actuator np.:
        # data.ctrl[0] = 0.5  # dla pierwszego jointa

        # krok symulacji
        mujoco.mj_step(model, data)

        # synchronizacja z viewerem
        viewer.sync()

        # pauza, żeby widzieć ruch
        time.sleep(dt)


