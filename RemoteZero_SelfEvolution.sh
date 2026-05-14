source /disk/deepdata/workspace/yl_workspace/envs/vlm_env/bin/activate
export LD_LIBRARY_PATH=/disk/deepdata/workspace/yl_workspace/envs/vlm_env/lib/python3.10/site-packages/nvidia/nvjitlink/lib:$LD_LIBRARY_PATH
BATCH_PER_DEVICE=4
GRAD_ACCUM_STEPS=4
MODEL_NAME="/disk/deepdata/workspace/yl_workspace/RemoteZero/Qwen2.5-VL-SelfEvol/v3-20260116-095156/checkpoint-1000-merged" # "/disk/deepdata/workspace/yl_workspace/RemoteZero/Qwen2.5-VL-SelfEvolution/v1-20260112-135147/checkpoint-120-merged"
DATA_PATH="/disk/deepdata/dataset/RemoteReason/RemoteZero/EarthReason_3200.json" # "/disk/deepdata/dataset/RemoteReason/RemoteZero/RemoteZero_train_3000.json"
VAL_PATH="/disk/deepdata/dataset/RemoteReason/data_samples/RemoteChat_val_200.json"
OUTPUT_DIR="/disk/deepdata/workspace/yl_workspace/RemoteZero/Qwen2.5-VL-SelfEvol"
NCCL_P2P_DISABLE=1 \
NCCL_IB_DISABLE=1 \
NPROC_PER_NODE=2 \
MAX_PIXELS=262144 \
CUDA_VISIBLE_DEVICES=4,5 \
swift rlhf \
    --rlhf_type grpo \
    --external_plugins ./custom/custom_plugin.py\
    --reward_funcs qwen3_format self_verify_reward \
    --attn_impl flash_attn \
    --model $MODEL_NAME \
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
    --lora_rank 4 \
    --lora_alpha 8 \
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
    --system /disk/deepdata/workspace/lhb_workspace/projects/swift/ms-swift/examples/train/grpo/prompt.txt \
    --deepspeed zero2