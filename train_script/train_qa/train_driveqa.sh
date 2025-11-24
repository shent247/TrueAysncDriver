# ===== 关键环境设置 =====
export CUDA_HOME=$CONDA_PREFIX
export PATH=$CUDA_HOME/bin:$PATH

# 确保所有库路径都包含在内
export LD_LIBRARY_PATH=$CUDA_HOME/lib:$CUDA_HOME/lib64:$LD_LIBRARY_PATH
export LIBRARY_PATH=$CUDA_HOME/lib:$CUDA_HOME/lib64:$LIBRARY_PATH
export CPATH=$CUDA_HOME/include:$CPATH

# 设置内存分配策略减少碎片
export PYTORCH_CUDA_ALLOC_CONF=max_split_size_mb:32

root_dir=./llama2
task_name=drive_qa

deepspeed --include=localhost:$1  llama2/sft_llama2_trainer.py \
--model_name_or_path /mnt/data/AsyncDriver/train_data/Planning-QA_data/llama-2-13b-chat-hf \
--train_files /mnt/data/AsyncDriver/train_data/Planning-QA_data/drive_qa_mini40k.json \
--validation_files /mnt/data/AsyncDriver/train_data/Planning-QA_data/drive_qa_mini2k.json \
--per_device_train_batch_size 2 \
--per_device_eval_batch_size 1 \
--do_train \
--do_eval \
--use_fast_tokenizer False \
--output_dir ${root_dir}/output/${task_name} \
--evaluation_strategy steps \
--learning_rate 1e-4 \
--gradient_accumulation_steps 40 \
--freeze_map_adapter True \
--num_train_epochs 1 \
--warmup_steps 25 \
--load_in_bits 4 \
--lora_r 8 \
--lora_alpha 32 \
--target_modules q_proj,k_proj,v_proj,o_proj,down_proj,gate_proj,up_proj \
--logging_dir ${root_dir}/tensorboard/${task_name} \
--logging_steps 10 \
--logging_strategy steps \
--save_strategy steps \
--preprocessing_num_workers 4 \
--save_total_limit 1 \
--save_steps 1000 \
--eval_steps 1000 \
--seed 7 \
--disable_tqdm False \
--ddp_find_unused_parameters False \
--block_size 1024 \
--report_to tensorboard \
--overwrite_output_dir \
--resize_token_embeddings True \
--map_input_size 256 \
--deepspeed ${root_dir}/ds_config.json \
--bf16 \
--bf16_full_eval \
--ddp_timeout 18000000 \
--gradient_checkpointing \
--add_special_tokens "<map>,</map>"
# --resume_from_checkpoint ${root_dir}/checkpoint-20400 \
# --layers_to_transform 39 \
