import os

def generate_slurm_script(dataset, model, gpus, prompt_method, script_number, hour):
    mail_user = os.environ.get("SLURM_MAIL_USER")
    mail_lines = "#SBATCH --mail-type=ALL\n"
    if mail_user:
        mail_lines += f"#SBATCH --mail-user={mail_user}\n"

    script_content = f"""#!/bin/bash
#SBATCH --nodes=1
#SBATCH -p a100-4,a100-8,msigpu,msigpu-long,a100-4-long,a100-8-long,preempt-gpu
#SBATCH --gres=gpu:{gpus}
#SBATCH --constraint=a100|a40|l40s|h100
#SBATCH --mem=50g
#SBATCH --time={hour}:00:00
{mail_lines}

source ~/.bashrc
conda activate medqa

python main.py --dataset {dataset} --model {model} --prompt_method {prompt_method} --gen --start_idx 0 --max_new_tokens 1024
"""
    
    # Create output directory if it doesn't exist
    os.makedirs(Dir, exist_ok=True)
    
    # Write the script to a file
    filename = f'{Dir}/zjob_{script_number}.sh'
    with open(filename, 'w') as f:
        f.write(script_content)
    return filename

# Configuration parameters
datasets = {
        "medqa": "12",
        "pubmedqa": "12",
        "medmcqa": "24",
        "headqa": "12",
    }

# models = ["Llama-3.3-70B", "Deepseek-llm-65B", "Phi-4", "Qwen2.5-72B"]
# models = ["Qwen2.5-3B", 'Qwen2.5-7B', 'Qwen2.5-14B', 'Qwen2.5-32B']
# models = ["Llama-3.1-8B"]
# models = ["Llama-3.1-8B"]
# prompting_methods = ["cot", "detailed_cot", "w100_cot", "w300_cot", "w500_cot", "selective_cot"]
# prompting_methods = ["detailed_cot", "w100_cot", "w300_cot", "w500_cot"]

# # Model size
Dir = "slurm_scripts_modelsize"
datasets = {
        "medqa": "24",
        "pubmedqa": "24",
        "medmcqa": "48",
        "headqa": "24",
    }
models = {
    "Qwen2.5-3B":1, 
    'Qwen2.5-14B':2, 
    'Qwen2.5-32B':4,
}
prompting_methods = ["detailed_cot", "selective_cot"]
script_index = 1


# curve
# Dir = "slurm_scripts_curve"
# datasets = {
#         "medqa": "24",
#         "pubmedqa": "24",
#         "medmcqa": "48",
#         "headqa": "24",
#     }
# models = {
#     'Qwen2.5-7B':1, 
# }
# prompting_methods = ["w200_cot", "w400_cot", "w600_cot"]
# script_index = 1

# Generate scripts
for prompt_method in prompting_methods:
    for model, gpus in models.items():
        for dataset, hour in datasets.items():

            filename = generate_slurm_script(
                dataset=dataset,
                model=model,
                gpus=gpus,
                prompt_method=prompt_method,
                script_number=script_index,
                hour=hour
            )

            print(f"Generated: {filename}")
            script_index += 1


# models = ['QwQ-32B', 'Qwen2.5-3B', 'Qwen2.5-7B', 'Qwen2.5-14B', 'Qwen2.5-32B', 
#           'QwQ-32B', 'Gemma-3-27b', 'Mistral-3.2-24B', 'Qwen3-32B']
# modelsL = ['Qwen2.5-72B', 'Meditron-70B', 'HuatuoGPT-o1-70B', 'ClinicalCamel-70B', 'PMC-LLaMA-13B', 
#             'MedGemma-27B', 'Llama3-Med42-70B']
# datasets = ['bc5cdr', 'ncbi', 'chemprot', 'ddi', 'medqa', 'pubmedqa', 'cochranepls', 'plos', 'ms2', 'pubmed', 'hoc', 'litcovid']
# 
