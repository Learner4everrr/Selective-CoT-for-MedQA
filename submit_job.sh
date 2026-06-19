#!/bin/bash
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=32
#SBATCH --mem-per-cpu=8000mb
#SBATCH -p dos-chs,a100-4-long,a100-8-long,a100-4,a100-8,msigpu
#SBATCH --gres=gpu:a100:4
#SBATCH --time=48:00:00
#SBATCH --mail-type=END,FAIL
# Add your own email line if desired, for example:
# #SBATCH --mail-user=your.email@example.com

# sh slurm_scripts_exp1/zjob_1.sh
# sh slurm_scripts_exp1/zjob_2.sh
# sh slurm_scripts_exp1/zjob_3.sh
# sh slurm_scripts_exp1/zjob_4.sh
# sh slurm_scripts_exp1/zjob_5.sh
# sh slurm_scripts_exp1/zjob_6.sh
# sh slurm_scripts_exp1/zjob_7.sh
# sh slurm_scripts_exp1/zjob_8.sh
# sh slurm_scripts_exp1/zjob_9.sh
# sh slurm_scripts_exp1/zjob_10.sh
# sh slurm_scripts_exp1/zjob_11.sh
# sh slurm_scripts_exp1/zjob_12.sh
# 
# sh slurm_scripts_exp1/zjob_100.sh
# sh slurm_scripts_exp1/zjob_101.sh
# sh slurm_scripts_exp1/zjob_102.sh
# sh slurm_scripts_exp1/zjob_103.sh
# sh slurm_scripts_exp1/zjob_104.sh
# sh slurm_scripts_exp1/zjob_105.sh
# sh slurm_scripts_exp1/zjob_106.sh
# sh slurm_scripts_exp1/zjob_107.sh
# sh slurm_scripts_exp1/zjob_108.sh
# sh slurm_scripts_exp1/zjob_109.sh
# sh slurm_scripts_exp1/zjob_110.sh
# sh slurm_scripts_exp1/zjob_111.sh

# sh slurm_scripts_exp1/zjob_69.sh
# sh slurm_scripts_exp1/zjob_71.sh

# sh slurm_scripts_exp1/zjob_120.sh
# sh slurm_scripts_exp1/zjob_121.sh
# sh slurm_scripts_exp1/zjob_122.sh
# sh slurm_scripts_exp1/zjob_123.sh
# sh slurm_scripts_exp1/zjob_124.sh
# sh slurm_scripts_exp1/zjob_125.sh
# sh slurm_scripts_exp1/zjob_126.sh
# sh slurm_scripts_exp1/zjob_127.sh
# sh slurm_scripts_exp1/zjob_128.sh
# sh slurm_scripts_exp1/zjob_129.sh
# sh slurm_scripts_exp1/zjob_130.sh
# sh slurm_scripts_exp1/zjob_131.sh


# sh slurm_scripts_exp1/zjob_140.sh
# sh slurm_scripts_exp1/zjob_141.sh
# sh slurm_scripts_exp1/zjob_142.sh
# sh slurm_scripts_exp1/zjob_143.sh
# sh slurm_scripts_exp1/zjob_144.sh
# sh slurm_scripts_exp1/zjob_145.sh
# sh slurm_scripts_exp1/zjob_146.sh
# sh slurm_scripts_exp1/zjob_147.sh
# sh slurm_scripts_exp1/zjob_148.sh
# sh slurm_scripts_exp1/zjob_149.sh
# sh slurm_scripts_exp1/zjob_150.sh
# sh slurm_scripts_exp1/zjob_151.sh


# sh slurm_scripts_exp2/zjob_1.sh
# sh slurm_scripts_exp2/zjob_2.sh
# sh slurm_scripts_exp2/zjob_3.sh
# sh slurm_scripts_exp2/zjob_4.sh
# sh slurm_scripts_exp2/zjob_5.sh
# sh slurm_scripts_exp2/zjob_6.sh
# sh slurm_scripts_exp2/zjob_7.sh
# sh slurm_scripts_exp2/zjob_8.sh
# sh slurm_scripts_exp2/zjob_9.sh
# sh slurm_scripts_exp2/zjob_10.sh
# sh slurm_scripts_exp2/zjob_11.sh
# sh slurm_scripts_exp2/zjob_12.sh

# sh slurm_scripts_exp2/zjob_60.sh
# sh slurm_scripts_exp2/zjob_61.sh
# sh slurm_scripts_exp2/zjob_62.sh
# sh slurm_scripts_exp2/zjob_63.sh
# sh slurm_scripts_exp2/zjob_64.sh
# sh slurm_scripts_exp2/zjob_65.sh
# sh slurm_scripts_exp2/zjob_66.sh
# sh slurm_scripts_exp2/zjob_67.sh
# sh slurm_scripts_exp2/zjob_68.sh
# sh slurm_scripts_exp2/zjob_69.sh
# sh slurm_scripts_exp2/zjob_70.sh
# sh slurm_scripts_exp2/zjob_71.sh


# sh slurm_scripts_exp_fewshot/zjob_10.sh
# sh slurm_scripts_exp_fewshot/zjob_11.sh
# sh slurm_scripts_exp_fewshot/zjob_12.sh
# sh slurm_scripts_exp_fewshot/zjob_13.sh
# sh slurm_scripts_exp_fewshot/zjob_14.sh
# sh slurm_scripts_exp_fewshot/zjob_15.sh
# sh slurm_scripts_exp_fewshot/zjob_16.sh
# sh slurm_scripts_exp_fewshot/zjob_17.sh
# sh slurm_scripts_exp_fewshot/zjob_18.sh

# sh slurm_scripts_exp_fewshot/zjob_20.sh
# sh slurm_scripts_exp_fewshot/zjob_21.sh
# sh slurm_scripts_exp_fewshot/zjob_22.sh
# sh slurm_scripts_exp_fewshot/zjob_23.sh
# sh slurm_scripts_exp_fewshot/zjob_24.sh
# sh slurm_scripts_exp_fewshot/zjob_25.sh
# sh slurm_scripts_exp_fewshot/zjob_26.sh
# sh slurm_scripts_exp_fewshot/zjob_27.sh
# sh slurm_scripts_exp_fewshot/zjob_28.sh

# sh slurm_scripts_exp_fewshot/zjob_30.sh
# sh slurm_scripts_exp_fewshot/zjob_31.sh
# sh slurm_scripts_exp_fewshot/zjob_32.sh
# sh slurm_scripts_exp_fewshot/zjob_33.sh
# sh slurm_scripts_exp_fewshot/zjob_34.sh
# sh slurm_scripts_exp_fewshot/zjob_35.sh
# sh slurm_scripts_exp_fewshot/zjob_36.sh
# sh slurm_scripts_exp_fewshot/zjob_37.sh
# sh slurm_scripts_exp_fewshot/zjob_38.sh


sh slurm_scripts_exp_medicalLLM/zjob_1.sh
sh slurm_scripts_exp_medicalLLM/zjob_2.sh
sh slurm_scripts_exp_medicalLLM/zjob_3.sh
sh slurm_scripts_exp_medicalLLM/zjob_4.sh
sh slurm_scripts_exp_medicalLLM/zjob_5.sh
sh slurm_scripts_exp_medicalLLM/zjob_6.sh
sh slurm_scripts_exp_medicalLLM/zjob_7.sh
sh slurm_scripts_exp_medicalLLM/zjob_8.sh
sh slurm_scripts_exp_medicalLLM/zjob_9.sh
sh slurm_scripts_exp_medicalLLM/zjob_10.sh
sh slurm_scripts_exp_medicalLLM/zjob_11.sh
sh slurm_scripts_exp_medicalLLM/zjob_12.sh
