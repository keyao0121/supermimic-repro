from pathlib import Path
from contextlib import ExitStack
import subprocess
import sys
import imageio_ffmpeg
import mujoco
import numpy as np
from PIL import Image, ImageDraw, ImageFont

base = Path(__file__).resolve().parent
run = Path(sys.argv[1]).resolve()
out = Path(sys.argv[2]).resolve()
labels = ["跑步", "走路"]
font = ImageFont.truetype("/System/Library/Fonts/STHeiti Medium.ttc", 18)
with ExitStack() as stack:
    clips = []
    for name in ["run1_subject5", "walk1_subject5"]:
        m = mujoco.MjModel.from_binary_path(str(run/f"{name}.mjb"))
        r = stack.enter_context(mujoco.Renderer(m, width=320, height=240))
        d = mujoco.MjData(m)
        actual = np.load(run / f"{name}-trajectory.npz")["qpos"]
        with np.load(base / "motions" / f"{name}.npz") as motion:
            ref = np.tile(m.qpos0, (len(actual), 1))
            ref[:, :3] = motion["root_pos_w"][:len(ref)]
            ref[:, 3:7] = motion["root_quat_w"][:len(ref)]
            for j, joint in enumerate(motion["joint_names"]):
                ref[:, m.joint(f"robot/{joint}").qposadr[0]] = motion["joint_pos"][:len(ref), j]
        camera = mujoco.MjvCamera()
        camera.lookat[:] = [*actual[0,:2], 0.72]
        camera.distance, camera.azimuth, camera.elevation = 2.85, 132, -12
        clips.append((m, d, r, camera, actual, ref))
    encoder = subprocess.Popen([imageio_ffmpeg.get_ffmpeg_exe(), "-v", "error","-f", "rawvideo", "-pix_fmt","rgb24","-s","640x560","-r","12.5","-i","-","-an","-vcodec","libx264","-pix_fmt","yuv420p","-movflags","+faststart",str(out)], stdin=subprocess.PIPE)
    count = max(len(c[4]) for c in clips)
    for t in range(count):
        frame = Image.new("RGB",(640,560),(247,248,250))
        draw = ImageDraw.Draw(frame)
        for row, (m,d,r,cam,actual,ref) in enumerate(clips):
            i = min(t,len(actual)-1)
            for col, (sequence, title) in enumerate([(ref, "参考动作"),(actual, "短训策略")]):
                d.qpos[:] = sequence[i]
                mujoco.mj_forward(m,d)
                r.update_scene(d, camera=cam)
                frame.paste(Image.fromarray(r.render()),(col*320,row*280+40))
                draw.text((col*320+10,row*280+6), f"{labels[row]} · {title}   {i/50:.2f} 秒",font=font,fill=(19,33,46))
        encoder.stdin.write(frame.tobytes())
    encoder.stdin.close()
    if encoder.wait(): raise RuntimeError("ffmpeg failed")
    print(out, count, "frames")
