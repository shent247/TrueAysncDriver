CUDA_VISIBLE_DEVICES=$1 python train_script/inference/simulator_llama4drive.py \
--planner /mnt/data/AsyncDriver/llama2/output/llm_load_pretrain_lora_gameformer/checkpoint-8400 \
--base_model /mnt/data/AsyncDriver/train_data/Planning-QA_data/llama-2-13b-chat-hf \
--planner_type llama4drive_lora_ins_wo_stop \
--save_dir asyncdriver_exp \
--ins_wo_stop \
--short_ins 30 \
--lora_r 8 \
--type $2 \
--simulation_root_path /mnt/data/AsyncDriver/past_simulation_results \