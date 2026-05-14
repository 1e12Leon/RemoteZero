# source /disk/deepdata/workspace/yl_workspace/Qwen3/bin/activate
# export LD_LIBRARY_PATH=/disk/deepdata/workspace/yl_workspace/Qwen3/lib/python3.10/site-packages/nvidia/nvjitlink/lib:$LD_LIBRARY_PATH
source /disk/deepdata/workspace/yl_workspace/envs/ms-swift/bin/activate
export LD_LIBRARY_PATH=/disk/deepdata/workspace/yl_workspace/ms-swift/lib/python3.10/site-packages/nvidia/nvjitlink/lib:$LD_LIBRARY_PATH
NCCL_IB_DISABLE=0
BATCH_PER_DEVICE=6
GRAD_ACCUM_STEPS=8
MODEL_NAME="/disk/deepdata/workspace/yl_workspace/RemoteZero/Qwen3-VL-8B-self_dapo/v4-20260314-170542/checkpoint-220-merged" #"/disk/deepdata/workspace/yl_workspace/RemoteZero/Qwen3-VL-8B-self/v0-20260227-101348/checkpoint-20-merged" # "/disk/deepdata/workspace/yl_workspace/RemoteZero/Qwen2.5-VL-SelfEvolution/v1-20260112-135147/checkpoint-120-merged"
DATA_PATH="/disk/deepdata/dataset/RemoteReason/RemoteZero/Qwen3_data/RemoteZero_Qwen3_train_Self_3200.json" # "/disk/deepdata/dataset/RemoteReason/RemoteZero/RemoteZero_train_3000.json"
VAL_PATH="/disk/deepdata/dataset/RemoteReason/RemoteZero/Qwen3_data/RemoteZero_Qwen3_val_updated.json"
OUTPUT_DIR="/disk/deepdata/workspace/yl_workspace/RemoteZero/Qwen3-VL-8B-self_dapo"
NPROC_PER_NODE=3 \
MAX_PIXELS=802816 \
CUDA_VISIBLE_DEVICES=1,2,3 \
swift rlhf \
    --rlhf_type grpo \
    --loss_type sapo \
    --tau_pos 1 \
    --tau_neg 1.05 \
    --external_plugins ./custom/custom_plugin.py\
    --reward_funcs qwen3_format self_verify_reward \
    --attn_impl sdpa \
    --model $MODEL_NAME \
    --model_type qwen3_vl \
    --train_type lora \
    --split_dataset_ratio 0.0 \
    --ddp_find_unused_parameters false \
    --dataset $DATA_PATH \
    --remove_unused_columns false \
    --torch_dtype bfloat16 \
    --num_train_epochs 5 \
    --per_device_train_batch_size $BATCH_PER_DEVICE \
    --per_device_eval_batch_size $BATCH_PER_DEVICE \
    --learning_rate 5e-6 \
    --lora_rank 8 \
    --lora_alpha 16 \
    --target_modules all-linear \
    --gradient_accumulation_steps $GRAD_ACCUM_STEPS \
    --gradient_checkpointing true \
    --eval_steps 40000 \
    --save_steps 5 \
    --save_total_limit 2 \
    --logging_steps 5 \
    --max_length 2048 \
    --output_dir $OUTPUT_DIR \
    --warmup_ratio 0.05 \
    --dataloader_num_workers 4 \
    --num_generations 4 \
    --temperature 0.9 \
    --report_to tensorboard \
    --system prompt.txt