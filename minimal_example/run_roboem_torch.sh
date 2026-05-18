#!/usr/bin/env bash
set -euo pipefail

# Before starting this, download the EM data (only wkw files supported) to
# 	minimal_example/EM_dataset/
# such that there is a subfolder '2012-09-28_ex145_07x2_ROI2016_corrected'
# Start in base directory with:
# 	./minimal_example/run_roboem_torch.sh

code_path=$(pwd)
min_ex_path="${code_path}/minimal_example"
py_script_path="${code_path}/python/RoboEM_Tracer"

model_name="rawonly_adaptive_elu_rerun_pol_corr_v3"
models_dir="${min_ex_path}/RoboEM_models/SBEM/"

pred_on_step=700002

taskdef_dir="${min_ex_path}/RoboEM_tracings"
taskdef_file="L4_calibration_axons_23.05.2019_ROI2016_corrected.mat"

configs_dir="${py_script_path}/configs/axons/"
config_file="axons_reset_config.yaml"

wkw_raw="${min_ex_path}/EM_dataset/2012-09-28_ex145_07x2_ROI2016_corrected/color/1"

cd "$py_script_path"

tracings_suffix="torch"

python -u tracer2_torch.py\
    --model_name="$model_name"\
    --models_dir="$models_dir"\
    --pred_on_step="$pred_on_step"\
    --taskdef_dir="$taskdef_dir"\
    --taskdef_file="$taskdef_file"\
    --configs_dir="$configs_dir"\
    --config_file="$config_file"\
    --tracings_suffix="$tracings_suffix"\
    --overwrite_existing\
    --integration_method="parabola"\
    --stepsize_factor=5\
    --wkw_raw="$wkw_raw"\
    --frac_av_mem_for_cache=0.8\
    --max_cache_size_GB=16\
    --ckpt_every_n_minutes=60\
    --ckpt_max_every_n_minutes=60

cd "$code_path"
