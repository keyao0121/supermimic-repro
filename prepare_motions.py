"""Run mjlab's CPU CSV converter with local output and no W&B publication."""
import sys
from pathlib import Path

import numpy as np

base = Path(__file__).resolve().parent
mjlab = base / "mjlab_research/src/mjlab"
source = (mjlab / "scripts/csv_to_npz.py").read_text()
# Only rendering and W&B depend on the simulation environment. Keep the
# upstream interpolation, joint order, derivatives and serialization intact.
begin = source.index("class MotionLoader:")
end = source.index('  print("Uploading to Weights & Biases')
converter = source[begin:end].replace('"/tmp/motion.npz"', 'output_name').replace(
    'print("Saving to /tmp/motion.npz...")', 'print(f"Saving to {output_name}")'
)
header = """import math
import numpy as np
import torch
from motion_math import axis_angle_from_quat, quat_conjugate, quat_mul, quat_slerp
"""
import importlib.util
spec = importlib.util.spec_from_file_location("motion_math", mjlab / "utils/lab_api/math.py")
motion_math = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = motion_math
spec.loader.exec_module(motion_math)
scope = {}
exec(compile(header + converter, str(mjlab / "scripts/csv_to_npz.py"), "exec"), scope)

for path in sorted((base / "motions").glob("*.csv")):
    dest = path.with_suffix(".npz")
    scope["main"](str(path), str(dest), device="cpu")
    with np.load(dest, allow_pickle=False) as clip:
        frames = len(clip["joint_pos"])
        assert clip["joint_pos"].shape == (frames, 29)
        assert clip["fps"].item() == 50
        assert len(set(clip["joint_names"])) == 29
        assert all(np.isfinite(clip[key]).all() for key in clip.files if key != "joint_names")
        assert np.max(np.abs(np.linalg.norm(clip["root_quat_w"], axis=1) - 1)) < 1e-3
        print(f"{path.stem} frames={frames} fps=50 duration={(frames-1)/50:.2f}s")
