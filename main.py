import os
import logging
import argparse
import pandas as pd
import numpy as np
import torch
from tqdm import tqdm
import json
import time
import dataset_manager
from model_manager import ModelBase, LlamaModel, GemmaModel, QwenModel, DeepseekModel, GptossModel
from prompt_manager import PromptBaseMethod, CoT, Judge


def generate_cot(args, dataset):
    prompt_method = args.prompt_class(args)

    logging.info("=====Start generating=====")
    logging.info(f"=====Will evaluate {args.end_idx - args.start_idx} items=====")
    results = []

    fw = open(args.cot_path_json, "w", encoding="utf-8")

    if args.prompt_method == "selective_cot":
        prompt = dataset.get_selective_reasoning_prompt()
    elif args.prompt_method == "cot":
        prompt = dataset.get_cot_prompt()
    elif args.prompt_method == "detailed_cot":
        prompt = dataset.get_detailed_cot_prompt()
    elif args.prompt_method == "w100_cot":
        prompt = dataset.get_words_cot_prompt(100)
    elif args.prompt_method == "w200_cot":
        prompt = dataset.get_words_cot_prompt(200)
    elif args.prompt_method == "w300_cot":
        prompt = dataset.get_words_cot_prompt(300)
    elif args.prompt_method == "w400_cot":
        prompt = dataset.get_words_cot_prompt(400)
    elif args.prompt_method == "w500_cot":
        prompt = dataset.get_words_cot_prompt(500)
    elif args.prompt_method == "w600_cot":
        prompt = dataset.get_words_cot_prompt(600)
    elif args.prompt_method == "baseline":
        prompt = dataset.get_prompt()
    else:
        raise ValueError(f"Prompt method {args.prompt_method} not supported.")

    logging.info(f"=="*30)
    logging.info(f"Prompt: {prompt}")
    logging.info(f"=="*30)

    for i in tqdm(range(args.start_idx, args.end_idx)):
        input, label = dataset.data['test'].iloc[i]['text'], dataset.data['test'].iloc[i]['label']

        reasoning, answer, total_tokens, duration = prompt_method.run(prompt, input)
        
        result_dict = {
            "index": i,
            "input": input,
            "label": label,
            "reasoning": reasoning,
            "answer": answer,
            "total_tokens": total_tokens,
            "duration": duration
        }

        results.append(result_dict)

        json.dump(result_dict, fw, indent=4, ensure_ascii=False)
        fw.write("\n")

    fw.close()

    with open(args.cot_path_json, "w", encoding="utf-8") as fw:
        json.dump(results, fw, indent=4, ensure_ascii=False)
    logging.info(f"Results saved to {args.cot_path_json}")

    logging.info("=====Generation finished=====")


    logging.info("=====Start evaluating=====")
    with open(args.cot_path_json, "r", encoding="utf-8") as fr:
        data = json.loads(fr.read())

    res_dict = {'total_tokens': 0, 'total_duration': 0.0}
    for item in data:
        res_dict['total_tokens'] += item['total_tokens']
        res_dict['total_duration'] += item['duration']

    res_dict.update(dataset.evaluate(data))

    logging.info("=====Evaluation finished=====")
    for key, value in res_dict.items():
        logging.info(f"{key}: {value}")
    
    with open(args.cot_result_path_json, "w", encoding="utf-8") as fw:
        json.dump(res_dict, fw, indent=4, ensure_ascii=False)
    logging.info(f"Results saved to {args.cot_result_path_json}")

    print(res_dict)

    return


def get_args():
    parser = argparse.ArgumentParser()
    # ===Arguments for dataset===
    parser.add_argument("--dataset", type=str, default="medqa", help="Dataset")
    parser.add_argument("--model", type=str, help="Model", default="Llama-3.1-8B")

    # ===Arguments for prompting method===
    parser.add_argument("--prompt_method", type=str, default=None, help="Prompting method", choices=["baseline", "cot", "detailed_cot", "w100_cot", "w200_cot", "w300_cot", "w400_cot", "w500_cot", "w600_cot", "selective_cot"])
    
    # ===Arguments for OPEN-SOURCE models===
    parser.add_argument("--temperature", type=float, default=0.1, help="temperature")
    parser.add_argument("--seed", type=int, default=42, help="seed for vllm inference")
    parser.add_argument("--max_new_tokens", type=int, default=256, help="maximum number of newly generated tokens")

    # ===Arguments for prompt===
    parser.add_argument("--few_shot", action="store_true", help="Few shot learning")
    parser.add_argument("--num_examples", type=int, default=1, help="Number of examples for few-shot setting")

    # ===Arguments for generation===
    parser.add_argument("--gen_cot", "--gen", action="store_true", dest="gen_cot", help="Generate model outputs and evaluate them")
    parser.add_argument("--start_idx", type=int, default=0, help="Start index for generation")
    parser.add_argument("--end_idx", type=int, default=None, help="End index for generation. If None, will generate until the end of the dataset.")

    # ===Arguments for judge===
    parser.add_argument("--judge", action="store_true", help="Only evaluate results")
    parser.add_argument("--judge_model", type=str, help="Model used for judging (required if --judge is True)")

    # ===Arguments for group decision===
    parser.add_argument("--reasoing_rating", action="store_true", help="Only evaluate results")
    parser.add_argument("--group_vote", action="store_true", help="Only evaluate results")
    parser.add_argument("--group_models", type=str, help="Models used for group decision (required if --reasoing_rating or group_vote is True)")

    args = parser.parse_args()
    
    if args.judge and not args.judge_model:
        parser.error("--judge_model is required when --judge is True")

    if (args.reasoing_rating or args.group_vote) and not args.group_models:
        parser.error("--group_models is required when --reasoing_rating is True")

    args.quantization = "none"

    timestamp = time.strftime("%Y%m%d_%H%M%S")
    args.cot_path_json = os.path.join(
        "logs", args.prompt_method, args.dataset, f"{args.model}.json"
    )
    args.cot_result_path_json = os.path.join(
        "results", args.prompt_method, args.dataset, 
        f"{args.model}_{args.start_idx}_{args.end_idx}_{timestamp}.json"
    )
    # args.judge_path_json = os.path.join(
    #     "logs", "judge", args.dataset, f"{args.judge_model}_judge_{args.model}.json"
    # )
    # args.group_result_path_json = os.path.join(
    #     "results", "reasoing_rating", args.dataset, f"{args.group_models}.json"
    # )
    # args.group_vote_path_json = os.path.join(
    #     "results", "group_vote", args.dataset, f"{args.group_models}.json"
    # )

    os.makedirs(os.path.dirname(args.cot_path_json), exist_ok=True)
    os.makedirs(os.path.dirname(args.cot_result_path_json), exist_ok=True)
    # os.makedirs(os.path.dirname(args.judge_path_json), exist_ok=True)
    # os.makedirs(os.path.dirname(args.group_result_path_json), exist_ok=True)
    # os.makedirs(os.path.dirname(args.group_vote_path_json), exist_ok=True)

    return args










if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    logging.info("Program starts")
    args = get_args()
    logging.info("Command line arguments:")
    for param, value in vars(args).items():
        logging.info("Argument %s: %s", param, value)
    
    model2id = {
        #general models
        "Llama-3.1-8B":("meta-llama/Llama-3.1-8B-Instruct", LlamaModel),
        "Llama-3.2-3B": ("meta-llama/Llama-3.2-3B-Instruct", LlamaModel),
        "Llama-3.2-1B": ("meta-llama/Llama-3.2-1B-Instruct", LlamaModel),
        "Llama-3.3-70B": ("meta-llama/Llama-3.3-70B-Instruct", LlamaModel),
        "Qwen2.5-3B": ("Qwen/Qwen2.5-3B-Instruct", QwenModel),
        "Qwen2.5-7B": ("Qwen/Qwen2.5-7B-Instruct", QwenModel),
        "Qwen2.5-14B": ("Qwen/Qwen2.5-14B-Instruct", QwenModel),
        "Qwen2.5-32B": ("Qwen/Qwen2.5-32B-Instruct", QwenModel),
        "Qwen2.5-72B": ("Qwen/Qwen2.5-72B-Instruct", QwenModel),
        "Qwen3-32B": ("Qwen/Qwen3-32B", QwenModel),
        "QwQ-32B": ("Qwen/QwQ-32B", QwenModel),
        "Gemma-2-27b": ("google/gemma-2-27b", GemmaModel),
        "Gemma-2-9b": ("google/gemma-2-9b-it", GemmaModel),
        "Gemma-2-2b": ("google/gemma-2-2b-it", GemmaModel),
        "Mistral-3.2-24B": ("mistralai/Mistral-Small-3.2-24B-Instruct-2506", LlamaModel),
        "Phi-4": ("microsoft/phi-4", LlamaModel),
        "Phi-4-reasoning": ("microsoft/Phi-4-reasoning", LlamaModel),
        "Deepseek-llm-65B": ("deepseek-ai/deepseek-llm-67b-chat", DeepseekModel),
        "Deepseek-llm-7b": ("deepseek-ai/deepseek-llm-7b-chat", DeepseekModel),
        "gpt-oss-20b": ("openai/gpt-oss-20b", GptossModel),
        "gpt-oss-120b": ("openai/gpt-oss-120b", GptossModel),

        #medical models
        "Meditron-70B": ("epfl-llm/meditron-70b",ModelBase),
        "HuatuoGPT-o1-70B": ("FreedomIntelligence/HuatuoGPT-o1-70B", ModelBase),
        "ClinicalCamel-70B": ("wanglab/ClinicalCamel-70B", ModelBase),
        "PMC-LLaMA-13B": ("axiong/PMC_LLaMA_13B", ModelBase),
        "MedGemma-27B": ("google/medgemma-27b-text-it", GemmaModel),
        "Llama3-Med42-70B": ("m42-health/Llama3-Med42-70B", LlamaModel),
    }

    dataset2id = {
        "medqa": "QA",
        "pubmedqa": "QA",
        "headqa": "QA",
        "medmcqa": "QA",
    }

    prompt2class = {
        "baseline": PromptBaseMethod,
        "cot": CoT,
        "detailed_cot": CoT,
        "w100_cot": CoT,
        "w200_cot": CoT,
        "w300_cot": CoT,
        "w400_cot": CoT,
        "w500_cot": CoT,
        "w600_cot": CoT,
        "selective_cot": CoT,
    }

    if args.model not in model2id:
        raise ValueError(f"Model {args.model} not supported. Available datasets: {list(model2id.keys())}")
    if args.dataset not in dataset2id:
        raise ValueError(f"Dataset {args.dataset} not supported. Available datasets: {list(dataset2id.keys())}")
    
    args.model_id = model2id[args.model][0]
    logging.info(f"MODEL: {args.model} ({args.model_id})")
    args.model_class = model2id[args.model][1]

    cls = getattr(dataset_manager, dataset2id[args.dataset.lower()])
    dataset = cls(args)
    args.end_idx = args.end_idx if args.end_idx is not None else len(dataset.data['test'])

    if args.prompt_method is None:
        args.prompt_class = PromptBaseMethod
    elif args.prompt_method in prompt2class:
        args.prompt_class = prompt2class[args.prompt_method]
    else:
        raise ValueError(f"Prompt method {args.prompt_method} not supported. Available prompt methods: {list(prompt2class.keys())}")

    if args.gen_cot:
        generate_cot(args, dataset)
    
    # if args.eval:
    #     evaluate(args, dataset)
    if args.judge:
        if args.judge_model not in model2id:
            raise ValueError(f"Judge model {args.judge_model} not supported. Available datasets: {list(model2id.keys())}")
        args.judge_model_id = model2id[args.judge_model][0]
        args.judge_model_class = model2id[args.judge_model][1]
        logging.info(f"JUDGE MODEL: {args.judge_model} ({args.judge_model_id})")

        judge(args, dataset)
    

    if args.reasoing_rating or args.group_vote:
        group_decision(args, dataset)

    logging.info("Program ends.")

    # Force exit after completion
    exit()
