#!/bin/bash
# Submit with your cluster's GPU partition/QoS, e.g.:
#   sbatch --partition=<gpu-partition> --qos=<qos> scripts/pie_retrain_4cl.sbatch
#SBATCH --job-name=pie_4cl
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=96G
#SBATCH --time=02:00:00
#SBATCH --output=logs/pie_4cl_%j.out
#SBATCH --error=logs/pie_4cl_%j.err

set -euo pipefail
export HF_HUB_OFFLINE="${HF_HUB_OFFLINE:-1}"
export PYTORCH_ALLOC_CONF=expandable_segments:True
PIE_WORK_DIR="${PIE_WORK_DIR:-$PWD/pie_work}"
export PIE_DATA_ROOT="${PIE_DATA_ROOT:-$PIE_WORK_DIR/data}"
export PIE_RUNS_ROOT="${PIE_RUNS_ROOT:-$PIE_WORK_DIR/runs_matched}"
export PIE_CACHE_DIR="${PIE_CACHE_DIR:-$PIE_WORK_DIR/cache}"
PIE_SPLITS_ROOT="${PIE_SPLITS_ROOT:-$PWD/manifests/splits/pie_single_screen}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-4}"
# Default invokes `pie` directly from the active ArcInstitute/pie environment;
# override PIE_CMD (e.g. "pixi run --manifest-path /path/to/pie_env/pixi.toml pie") if using pixi.
PIE_CMD="${PIE_CMD:-pie}"
GPU_LOG="${PIE_WORK_DIR}/gpu_pie_4cl_${SLURM_JOB_ID:-local}.csv"

mkdir -p "$PIE_RUNS_ROOT"

nvidia-smi --query-gpu=timestamp,utilization.gpu,utilization.memory,memory.used --format=csv -l 15 > "$GPU_LOG" &
MON_PID=$!
trap "kill $MON_PID 2>/dev/null || true" EXIT

run_pair() {
  local c1="$1"
  local c2="$2"
  echo "=== [$(date -Is)] Starting PIE pair: $c1 + $c2 ==="
  $PIE_CMD train experiment=replogle_wdataset \
    experiment_name="matched_${c1}" \
    data.split_dir="${PIE_SPLITS_ROOT}/${c1}" \
    data.batch_size=32 data.num_workers=4 \
    trainer.devices=1 trainer.max_steps=2000 trainer.accumulate_grad_batches=1 \
    trainer.val_every_n_steps=250 scheduler.constant_steps=1600 \
    logger.enabled=false overwrite=true &
  local p1=$!
  $PIE_CMD train experiment=replogle_wdataset \
    experiment_name="matched_${c2}" \
    data.split_dir="${PIE_SPLITS_ROOT}/${c2}" \
    data.batch_size=32 data.num_workers=4 \
    trainer.devices=1 trainer.max_steps=2000 trainer.accumulate_grad_batches=1 \
    trainer.val_every_n_steps=250 scheduler.constant_steps=1600 \
    logger.enabled=false overwrite=true &
  local p2=$!
  wait "$p1"
  wait "$p2"
  echo "=== [$(date -Is)] Finished PIE training pair: $c1 + $c2; running eval ==="
  for c in "$c1" "$c2"; do
    $PIE_CMD eval experiment_name="matched_${c}" ckpt=best_auprc \
      split_path="${PIE_SPLITS_ROOT}/${c}/test.json" \
      row_set=test save_predictions=true overwrite=true batch_size=32
  done
}

run_pair k562 rpe1
run_pair hepg2 jurkat

kill "$MON_PID" 2>/dev/null || true
wait "$MON_PID" 2>/dev/null || true
echo "=== [$(date -Is)] ALL 4 MATCHED PIE SCREENS DONE ==="
