#!/bin/bash
# Run from the Vidur checkout with its environment active.
set -eu
script="$(cd "$(dirname "$0")" && pwd)/vidur_overlap.py"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 WANDB_MODE=disabled
for chunk in 0 16 64 256 512; do
  PYTHONPATH=. nice -n 10 python "$script" "$chunk" \
    --seed 42 --no-metrics_config_store_plots --no-metrics_config_enable_chrome_trace \
    --metrics_config_output_dir "${OUT:-./sim-output}" --metrics_config_cache_dir "${CACHE:-./sim-cache}" \
    --random_forrest_execution_time_predictor_config_num_training_job_threads 2 \
    --random_forrest_execution_time_predictor_config_num_estimators 64 \
    --random_forrest_execution_time_predictor_config_max_depth 16 \
    --random_forrest_execution_time_predictor_config_min_samples_split 2 \
    --replica_config_device a100 --replica_config_model_name meta-llama/Meta-Llama-3-8B \
    --cluster_config_num_replicas 1 --replica_config_tensor_parallel_size 1 \
    --replica_scheduler_config_type sarathi \
    --sarathi_scheduler_config_batch_size_cap 512 \
    --random_forrest_execution_time_predictor_config_prediction_max_prefill_chunk_size 16384 \
    --random_forrest_execution_time_predictor_config_prediction_max_batch_size 512
done
