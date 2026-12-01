#!/bin/bash
#-------------------------------------------------------------------------------
#  SBATCH CONFIG
#-------------------------------------------------------------------------------
## resources
#SBATCH -p pal-lab
##SBATCH --nodelist=g021,g024, g022, g023
##SBATCH -N4
#SBATCH -N1
##SBATCH --ntasks-per-node=1
#SBATCH -n1
#SBATCH -c 4
#SBATCH --mem 100G
#SBATCH --time 2-00:00:00
##SBATCH --reservation=pal-lab
#SBATCH --account=pal-lab
#SBATCH --gres gpu:V100-PCIE-32GB:1

## labels and outputs
#SBATCH --job-name=rmem_sam_50
#SBATCH --output=rmem_sam_50-%j.out  # %j is the unique jobID

## notifications
#SBATCH --mail-user=esdft@missouri.edu  # email address for notifications
#SBATCH --mail-type=ALL  # which type of notifications to send
#-------------------------------------------------------------------------------



source activate rmem

cd /cluster/VAST/civalab/results/RMem/aot_plus




exp="aotplus"
# exp="debug"
gpu_num="1"
devices="0"

# model="aott"
# model="aots"
# model="aotb"
# model="aotl"
# model="r50_aotl"
model="r50_deaotl"
	
stage="pre_vost"
result_path=$(python -c "from tools.get_config import get_config ;cfg = get_config('$stage', '$exp', '$model') ;print(cfg.DIR_RESULT)")
echo "result_path=$result_path"


dataset="vost"
split="val"
eval_name="debug"
CUDA_VISIBLE_DEVICES=${devices} python tools/eval.py --result_path ${result_path} \
	--exp_name ${exp} \
	--stage ${stage} \
	--model ${model} \
	--dataset ${dataset} --split ${split} --gpu_num ${gpu_num} --ms 1.0 \
	--ckpt_path pretrain_models/aotplus_R50_DeAOTL_Temp_pe_Slot_4_ema_20000.pth \
	--eval_name ${eval_name} \
	--latter_mem_len 8 \
	--fix_random \
	# --debug_fix_random


result_path="${result_path}/eval/${dataset}/${eval_name}/"
echo "result_path=$result_path"


model_name=$(python -c "from configs.models.$model import ModelConfig ;print(ModelConfig().MODEL_NAME)")
cd ../evaluation
python ./evaluation_method.py --results_path "../aot_plus/${result_path}" --dataset_path ${dataset} --re
