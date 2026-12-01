"""Evaluate the 9,350-iteration checkpoint from frame zero on each training clip."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch
from mjlab.envs import ManagerBasedRlEnv
from mjlab.rl import RslRlVecEnvWrapper
from mjlab.tasks.registry import load_env_cfg
import supermimic.tasks
from supermimic.representations import extract_actor_goal
from supermimic.runners.supermimic_runner import SuperMimicRunnerCfg, build_world_model, build_actor
from supermimic.tasks.task_spec import build_actor_obs_td

parser = argparse.ArgumentParser()
parser.add_argument("run", type=Path)
parser.add_argument("--motion-dir", type=Path)
parser.add_argument("--output", type=Path, required=True)
args = parser.parse_args()
base = Path(__file__).resolve().parent
checkpoint = args.run / "actor.pt"
cfg = SuperMimicRunnerCfg(actor_hidden_dims=(512, 512, 256), dynamics_hidden_dims=(768, 768, 512), critic_hidden_dims=(256, 128))
out = args.output
out.mkdir(exist_ok=False)
motion_dir = args.motion_dir or base.parent / "motions"
clips = sorted(motion_dir.glob("*.npz"))
if len(clips) != 2:
    raise ValueError(f"Expected two evaluation clips in {motion_dir}, got {len(clips)}")
results = []
for clip in clips:
    ec = load_env_cfg("SuperMimic-GenCoord-G1", play=True)
    ec.scene.num_envs = 1
    ec.seed = 42
    ec.auto_reset = False
    ec.sim.nconmax = 256
    ec.commands["motion"].motion_file = str(clip)
    env = RslRlVecEnvWrapper(ManagerBasedRlEnv(cfg=ec, device="cpu"))
    try:
        torch.set_num_threads(1)
        wm = build_world_model(cfg, env, "cpu")
        wm.load_bundle(torch.load(checkpoint.with_name("world_model.pt"), map_location="cpu"))
        actor = build_actor(cfg, wm, "cpu")
        actor.load_state_dict(torch.load(checkpoint, map_location="cpu"))
        actor.eval()
        obs, _ = env.reset()
        motion = env.unwrapped.command_manager.get_term("motion")
        assert motion.cfg.sampling_mode == "start" and int(motion.time_steps.item()) == 1
        manager = env.unwrapped.termination_manager
        ctx = wm.sim_context.read(env.unwrapped)
        sim = env.unwrapped.sim

        compute_terms = manager.compute
        terminal_qpos = None
        def capture_terminal():
            global terminal_qpos
            done_mask = compute_terms()
            if done_mask.item():
                terminal_qpos = sim.data.qpos[0].cpu().numpy().copy()
            return done_mask
        manager.compute = capture_terminal
        qpos = []
        steps = motion.motion.time_step_total
        joint_mse = []
        body_pos = []
        ref_pos = []
        terms = []
        with torch.inference_mode():
            for step in range(steps):
                state = wm.representation.represent(obs["full_state"])
                sensor = wm.representation.compute_actor_sensor(state, ctx)
                goal = extract_actor_goal(obs["goal"])
                action = actor(build_actor_obs_td({"motion": goal}, sensor.unsqueeze(1)))
                reference_index = int(motion.time_steps.item())
                qpos.append(sim.data.qpos[0].cpu().numpy().copy())
                joint_mse.append(float((motion.robot_joint_pos-motion.joint_pos).square().mean()))
                body_pos.append(motion.robot_body_pos_w[0].cpu().numpy().copy())
                ref_pos.append(motion.body_pos_w[0].cpu().numpy().copy())
                obs, _, done, _ = env.step(action)
                if done.item():
                    assert terminal_qpos is not None
                    qpos.append(terminal_qpos)
                    terms = [name for name in manager.active_terms if manager.get_term(name).item()]
                    break
        np.savez_compressed(out / f"{clip.stem}-trajectory.npz", qpos=qpos, actual=body_pos, reference=ref_pos,
                            body_names=np.array(motion.cfg.body_names), joint_mse=joint_mse)
        row = dict(clip=clip.stem, frames=steps, steps=step+1, terms=terms,
                   last_reference=reference_index, complete=terms == ["motion_end"] and reference_index == steps-1, joint_rmse_rad=float(np.sqrt(np.mean(joint_mse))))
        results.append(row)
        print(json.dumps(row), flush=True)
        (out / f"{clip.stem}.json").write_text(json.dumps(row, indent=2))
    finally:
        env.close()
(out / "evaluation.json").write_text(json.dumps(results, indent=2))
