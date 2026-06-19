#!/bin/bash
#SBATCH --nodes=1
#SBATCH -p dos-chs,a100-4-long,a100-8-long,a100-4,a100-8,msigpu
#SBATCH --gres=gpu:a100:1
#SBATCH --mem=50g
#SBATCH --time=12:00:00
#SBATCH --mail-type=END,FAIL
# Add your own email line if desired, for example:
# #SBATCH --mail-user=your.email@example.com


dataset="medqa"
# dataset="pubmedqa"
# dataset="headqa"
# dataset="medmcqa"

python main.py --dataset "${dataset}" --model Qwen2.5-7B --prompt_method cot --start_idx 0 --gen --max_new_tokens 1024
python main.py --dataset "${dataset}" --model Qwen2.5-7B --prompt_method selective_cot --start_idx 0 --gen --max_new_tokens 1024

# python main.py --dataset "${dataset}" --model Llama-3.1-8B --prompt_method cot --start_idx 0 --gen --max_new_tokens 1024
# python main.py --dataset "${dataset}" --model Phi-4 --prompt_method cot --start_idx 0 --gen --max_new_tokens 1024
# python main.py --dataset "${dataset}" --model Deepseek-llm-7b --prompt_method cot --start_idx 0 --gen --max_new_tokens 1024
# python main.py --dataset "${dataset}" --model gpt-oss-20b --prompt_method cot --start_idx 0 --gen --max_new_tokens 1024
