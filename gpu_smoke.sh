#!/usr/bin/env bash
set -euo pipefail
base="$(cd "$(dirname "$0")" && pwd)"
cd "$base"
python="$base/runtime/venv/bin/python"
card="$(python3 - <<'PY'
import subprocess
def smi(query):
    return subprocess.check_output(["nvidia-smi",query,"--format=csv,noheader,nounits"], text=True)
for row in smi("--query-gpu=index,uuid,memory.free,utilization.gpu").splitlines():
    idx, uid, free, util = map(str.strip, row.split(","))
    if idx == "7":
        if int(free) < 24576:
            raise SystemExit(f"GPU 7 has only {free} MiB free")
        print(idx)
        break
else:
    raise SystemExit("GPU 7 unavailable")
PY
)"
run="$(mktemp -d "$base/gpu-smoke-XXXXXXXX")"
cd "$run"
echo "RUN_DIR=$run GPU=$card"
export CUDA_VISIBLE_DEVICES="$card" WANDB_MODE=disabled WANDB_ERROR_REPORTING=false PYTHONUNBUFFERED=1
# The artifact helper instantiates wandb.Api() even when run logging is disabled.
export WANDB_BASE_URL=http://127.0.0.1:9 NETRC=/dev/null
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export TORCH_COMPILE_DISABLE=1 TORCHDYNAMO_DISABLE=1
export XDG_CACHE_HOME="$base/runtime/cache" WANDB_CACHE_DIR="$base/runtime/wandb-cache"
export WANDB_CONFIG_DIR="$run/wandb-config" WANDB_DATA_DIR="$run/wandb-data"
export TMPDIR=/home/ubuntu/data0/xky/.tmp MPLCONFIGDIR="$base/runtime/matplotlib"
export WARP_CACHE_PATH="$base/runtime/warp-cache" MUJOCO_GL=egl
mkdir -p "$XDG_CACHE_HOME" "$WANDB_CONFIG_DIR" "$WANDB_DATA_DIR" "$WANDB_CACHE_DIR" "$WARP_CACHE_PATH" "$MPLCONFIGDIR"
cp "$base/gpu_smoke.sh" command.sh
wheel="$base/runtime/wheels/warp_lang-1.18.0+cu12-py3-none-manylinux_2_28_x86_64.whl"
echo "6dda3c163dde4edaa7d46ade9fff3ddb1126ee7b147d9d890cd38cc70dafd656  $wheel" | sha256sum -c - > warp-setup.log
UV_CACHE_DIR=/home/ubuntu/data0/xky/.cache/uv /home/ubuntu/data0/xky/envs/xky_lf/bin/uv pip install --offline --no-deps --python "$python" "$wheel" >> warp-setup.log 2>&1
{
 date -u
 git -C "$base/supermimic" rev-parse HEAD
 git -C "$base/mjlab_research" rev-parse HEAD
 sha256sum "$base"/motions-from-mac/*.npz
 nvidia-smi --id="$card" --query-gpu=index,uuid,name,memory.free,memory.total,utilization.gpu,driver_version --format=csv
 "$python" -c 'import torch,warp,mujoco; print(torch.__version__,torch.version.cuda,mujoco.__version__,warp.__version__); assert torch.cuda.is_available(); warp.init(); assert warp.is_cuda_available(); print(torch.cuda.get_device_name(0),warp.get_cuda_device_count())'
} > provenance.txt 2>&1
/usr/bin/time -v "$python" "$base/supermimic/src/supermimic/scripts/train.py" SuperMimic-GenCoord-G1 \
 --device cuda:0 --env.seed 42 --num-envs 32 --env.sim.nconmax 256 \
 --motion-file "$base/motions-from-mac/run1_subject5.npz,$base/motions-from-mac/walk1_subject5.npz" \
 --runner.run-name single-A6000-smoke --runner.max-iterations 201 --runner.log-interval 20 --runner.save-interval 200 \
 --runner.buffer-size 128 --runner.replay-ratio 4 --runner.wm.num-batches 1 --runner.wm.batch-size 32 \
 --runner.wm.horizon 4 --runner.policy.batch-size 32 --runner.policy.horizon 4 \
 --runner.actor-hidden-dims '(64,64)' --runner.dynamics-hidden-dims '(64,64)' \
 --runner.critic-hidden-dims '(64,64)' > training.log 2>&1 &
child=$!
echo "UTC,training_pid,training_memory_MiB" > training-memory.csv
while [[ -e /proc/$child/status ]]; do
 python_pid="$(ps --ppid "$child" -o pid= | awk 'NR==1 {print $1}' || true)"
 if [[ -n "$python_pid" ]]; then
   used="$(nvidia-smi --id="$card" --query-compute-apps=pid,used_memory --format=csv,noheader,nounits | awk -F, -v pid="$python_pid" '$1+0 == pid {print $2+0}')"
   if [[ -n "$used" ]]; then
     echo "$(date -u '+%FT%TZ'),$python_pid,$used" >> training-memory.csv
   fi
 fi
 date -u '+%FT%TZ' >> resource.log
 nvidia-smi --id="$card" --query-gpu=memory.used,utilization.gpu --format=csv,noheader,nounits >> resource.log
 nvidia-smi --id="$card" --query-compute-apps=pid,used_memory --format=csv,noheader,nounits >> resource.log
 sleep 4
done
wait "$child"
