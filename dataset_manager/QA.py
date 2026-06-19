import os
import pandas as pd
import numpy as np
import json
import logging
from sklearn.preprocessing import MultiLabelBinarizer
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score

class QA:
    def __init__(self, args, dir=None):
        self.args = args

        current_dir = os.path.dirname(__file__)
        if self.args.dataset == 'medqa':
            self.dir = os.path.join(current_dir, '..', 'data/[QA]MedQA/datasets/full_set')
        elif self.args.dataset == 'pubmedqa':
            self.dir = os.path.join(current_dir, '..', 'data/[QA]PubMedQA/datasets/full_set')
        elif self.args.dataset == 'headqa':
            self.dir = os.path.join(current_dir, '..', 'data/[QA]HeadQA')
        elif self.args.dataset == 'medmcqa':
            self.dir = os.path.join(current_dir, '..', 'data/[QA]MedMCQA')
        else:
            raise ValueError(f"Unsupported dataset: {self.args.dataset}")

        self.data = None
        # Paths for train, dev, and test sets
        
        self.read_files()

        logging.info("=====dataset examples=====")
        # print(self.data)
        print(self.data['test'][0:5])
        print(self.data['test'].iloc[0].to_dict())
        logging.info("==============================")

        self.examples = self.get_examples()

    def read_files(self):
        """Read all TSV files and store them in a structured format."""
        if self.args.dataset in ['headqa', 'medmcqa']:
            self.train_file = os.path.join(self.dir, 'train.json')
            self.dev_file = os.path.join(self.dir, 'dev.json')
            self.test_file = os.path.join(self.dir, 'test.json')
            self.data = {
                'train': self._read_headqa_json(self.train_file),
                'dev': self._read_headqa_json(self.dev_file),
                'test': self._read_headqa_json(self.test_file)
            }
        else:
            self.train_file = os.path.join(self.dir, 'train.tsv')
            self.dev_file = os.path.join(self.dir, 'dev.tsv')
            self.test_file = os.path.join(self.dir, 'test.tsv')
            self.data = {
                'train': self._read_tsv(self.train_file),
                'dev': self._read_tsv(self.dev_file),
                'test': self._read_tsv(self.test_file)
            }
    
    def _read_headqa_json(self, file_path):
        """Read a single JSON file and return structured data."""
        with open(file_path, 'r', encoding='utf-8') as f:
            data = json.load(f)
        
        data = pd.DataFrame(data).rename(columns={"question": "text", "answer": "label"})

        return data
        
    def _read_tsv(self, file_path):
        """Read a single TSV file and return structured data."""
        if self.args.dataset == 'medqa':
            try:
                df = pd.read_csv(file_path, sep='\t', header=0)
                # return df
                data = []
                for _, row in df.iterrows():
                    options = eval(row['options'])
                    item = {
                        'text': row['question']+"\n" + "\n".join([opt['key'] + ". " + opt['value'] for opt in options]),
                        'label': row['answer_idx']
                    }
                    data.append(item)
                data = pd.DataFrame(data)
                return data
            except Exception as e:
                return None
        elif self.args.dataset == 'pubmedqa':
            try:
                df = pd.read_csv(file_path, sep='\t', header=0)
                data = []
                for _, row in df.iterrows():
                    item = {
                        'text': row['QUESTION'] +"\n" + "Abstract: " + " ".join(eval(row['CONTEXTS'])),
                        'label': row['final_decision']
                    }
                    data.append(item)
                data = pd.DataFrame(data)
                return data
            except Exception as e:
                return None
        else:
            raise ValueError(f"Unsupported dataset: {self.args.dataset}")
    
    def evaluate(self, response_groundtruth_pairs):
        """Evaluate the model predictions against the ground truth."""

        # Prepare all ground truths and predictions
        ground_truths = [[item['label'].strip().lower()] for item in response_groundtruth_pairs]
        predictions = [[item['answer'].split(".")[0].strip().lower()] for item in response_groundtruth_pairs]

        # Transform using MultiLabelBinarizer
        mlb = MultiLabelBinarizer()
        y_true = mlb.fit_transform(ground_truths)
        y_pred = mlb.transform(predictions)

        # Calculate metrics for all samples at once
        accuracy = accuracy_score(y_true, y_pred)
        micro_precision = precision_score(y_true, y_pred, average='micro')
        micro_recall = recall_score(y_true, y_pred, average='micro')
        micro_f1 = f1_score(y_true, y_pred, average='micro')
        macro_precision = precision_score(y_true, y_pred, average='macro')
        macro_recall = recall_score(y_true, y_pred, average='macro')
        macro_f1 = f1_score(y_true, y_pred, average='macro')

        metrics = {
            'accuracy': accuracy,
            'micro_precision': micro_precision,
            'micro_recall': micro_recall,
            'micro_f1': micro_f1,
            'macro_precision': macro_precision,
            'macro_recall': macro_recall,
            'macro_f1': macro_f1,
            "scores": accuracy
        }

        
        print(json.dumps(metrics, indent=4))
        return metrics

    def get_prompt(self):

        if self.args.dataset == 'medqa':
            prompt = (
                "### Instructions: \n"
                "Your task is to answer medical questions with the provided choices. Only output the answer option (A/B/C/D/E) as answer. \n"
                "INPUT: The input consists of a question followed by several choices. \n"
                "OUTPUT: Answer each question by providing one of the following options: A, B, C, D, E. \n\n"
            )
        elif self.args.dataset == 'pubmedqa':
            prompt = (
                "### Instructions: \n"
                "Your task is to answer biomedical questions using the given abstract. Only output yes, no, or maybe as answer.  \n"
                "INPUT: The input is a question followed by an abstract. \n"
                "OUTPUT: Answer each question by providing one of the following options: yes, no, maybe. \n\n"
            )
        elif self.args.dataset == 'headqa':
            prompt = (
                "### Instructions: \n"
                "Your task is to answer multiple-choice questions. Only output the answer option (A/B/C/D/E) as answer. \n"
                "INPUT: The input consists of a question followed by several choices. \n"
                "OUTPUT: Answer each question by providing one of the following options: A, B, C, D, E. \n\n"
            )
        elif self.args.dataset == 'medmcqa':
            prompt = (
                "### Instructions: \n"
                "Your task is to answer medical questions with the provided choices. Only output the answer option (A/B/C/D) as answer. \n"
                "INPUT: The input consists of a question followed by several choices. \n"
                "OUTPUT: Answer each question by providing one of the following options: A, B, C, D. \n\n"
            )

        if self.args.few_shot:
            examples = self.get_examples()
            prompt += "### Example(s):\n" + "\n".join(examples) + "\n\n"

        prompt += (
            "### Input: {input}\n\n"
            "### Output: "
        )
        
        return prompt
        
    ## Brief CoT prompt
    def get_cot_prompt(self):
        """Return the prompt format for the dataset."""

        if self.args.dataset == 'medqa':
            prompt = (
                "### Instructions:\n"
                "Your task is to answer medical questions with the provided choices.\n\n"
                "### Input:\n{input}\n\n"
                "First, briefly explain your reasoning step by step.\n"
                "Then, output only the answer option ([A], [B], [C], [D], or [E]) enclosed in square brackets.\n"
                "Example: the final answer is [C]\n\n"
            )
        elif self.args.dataset == 'pubmedqa':
            prompt = (
                "### Instructions:\n"
                "Your task is to answer biomedical questions using the given abstract.\n\n"
                "### Input:\n{input}\n\n"
                "First, briefly explain your reasoning step by step.\n"
                "Then, output only one of the following options: [yes], [no], or [maybe].\n\n"
            )
        elif self.args.dataset == 'headqa':
            prompt = (
                "### Instructions:\n"
                "Your task is to answer multiple-choice questions.\n\n"
                "### Input:\n{input}\n\n"
                "First, briefly explain your reasoning step by step.\n"
                "Then, output only the answer option ([A], [B], [C], [D], or [E]) enclosed in square brackets.\n"
                "Example: the final answer is [C]\n\n"
            )
        elif self.args.dataset == 'medmcqa':
            prompt = (
                "### Instructions:\n"
                "Your task is to answer medical questions with the provided choices.\n\n"
                "### Input:\n{input}\n\n"
                "First, briefly explain your reasoning step by step.\n"
                "Then, output only the answer option ([A], [B], [C], or [D]) enclosed in square brackets.\n"
                "Example: the final answer is [C]\n\n"
            )
        else:
            raise ValueError(f"Unsupported dataset for CoT prompt: {self.args.dataset}")
        
        return prompt
    
    ## detailed Cot prompt
    def get_detailed_cot_prompt(self):
        """Return the detailed CoT prompt format."""
        if self.args.dataset == 'medqa':
            prompt = (
                "### Instructions:\n"
                "Your task is to answer medical questions with the provided choices.\n\n"
                "### Input:\n{input}\n\n"
                "First, provide a detailed step-by-step explanation of your reasoning process.\n"
                "Then, output only the answer option ([A], [B], [C], [D], or [E]) enclosed in square brackets.\n"
                "Example: the final answer is [C]\n\n"
            )
        elif self.args.dataset == 'pubmedqa':
            prompt = (
                "### Instructions:\n"
                "Your task is to answer biomedical questions using the given abstract.\n\n"
                "### Input:\n{input}\n\n"
                "First, provide a detailed step-by-step explanation of your reasoning process.\n"
                "Then, output only one of the following options: [yes], [no], or [maybe].\n\n"
            )
        elif self.args.dataset == 'headqa':
            prompt = (
                "### Instructions:\n"
                "Your task is to answer multiple-choice questions.\n\n"
                "### Input:\n{input}\n\n"
                "First, provide a detailed step-by-step explanation of your reasoning process.\n"
                "Then, output only the answer option ([A], [B], [C], [D], or [E]) enclosed in square brackets.\n"
                "Example: the final answer is [C]\n\n"
            )
        elif self.args.dataset == 'medmcqa':
            prompt = (
                "### Instructions:\n"
                "Your task is to answer medical questions with the provided choices.\n\n"
                "### Input:\n{input}\n\n"
                "First, provide a detailed step-by-step explanation of your reasoning process.\n"
                "Then, output only the answer option ([A], [B], [C], or [D]) enclosed in square brackets.\n"
                "Example: the final answer is [C]\n\n"
            )
        else:
            raise ValueError(f"Unsupported dataset for detailed CoT prompt: {self.args.dataset}")
        
        return prompt
    
    ## predefined number of words Cot prompt
    def get_words_cot_prompt(self, word_number=100):
        """Return the words-limited CoT prompt format."""
        if self.args.dataset == 'medqa':
            prompt = (
                "### Instructions:\n"
                "Your task is to answer medical questions with the provided choices.\n\n"
                "### Input:\n{input}\n\n"
                f"First, explain your reasoning step by step in approximately {word_number} words.\n"
                "Then, output only the answer option ([A], [B], [C], [D], or [E]) enclosed in square brackets.\n"
                "Example: the final answer is [C]\n\n"
            )
        elif self.args.dataset == 'pubmedqa':
            prompt = (
                "### Instructions:\n"
                "Your task is to answer biomedical questions using the given abstract.\n\n"
                "### Input:\n{input}\n\n"
                f"First, explain your reasoning step by step in approximately {word_number} words.\n"
                "Then, output only one of the following options: [yes], [no], or [maybe].\n\n"
            )
        elif self.args.dataset == 'headqa':
            prompt = (
                "### Instructions:\n"
                "Your task is to answer multiple-choice questions.\n\n"
                "### Input:\n{input}\n\n"
                f"First, explain your reasoning step by step in approximately {word_number} words.\n"
                "Then, output only the answer option ([A], [B], [C], [D], or [E]) enclosed in square brackets.\n"
                "Example: the final answer is [C]\n\n"
            )
        elif self.args.dataset == 'medmcqa':
            prompt = (
                "### Instructions:\n"
                "Your task is to answer medical questions with the provided choices.\n\n"
                "### Input:\n{input}\n\n"
                f"First, explain your reasoning step by step in approximately {word_number} words.\n"
                "Then, output only the answer option ([A], [B], [C], or [D]) enclosed in square brackets.\n"
                "Example: the final answer is [C]\n\n"
            )
        else:
            raise ValueError(f"Unsupported dataset for words-limited CoT prompt: {self.args.dataset}")
        
        return prompt





    def get_selective_reasoning_prompt(self):
        """Return the selective reasoning prompt format."""
        if self.args.dataset == 'medqa':
            prompt = (
                "### Instructions:\n"
                "You are given a medical question with multiple choices. Your task is to first decide whether the question requires detailed reasoning to answer correctly.\n"
                "If you determine that reasoning is necessary, provide a step-by-step explanation followed by the final answer choice enclosed in square brackets (e.g., [A], [B], [C], [D], or [E]).\n"
                "If you believe the question can be answered directly without additional reasoning, simply provide the final answer choice in square brackets.\n\n"
                "### Input:\n{input}\n\n"
                "### Output:\n"
                "If reasoning is needed, explain your reasoning step by step, then provide the final answer choice in square brackets.\n"
                "If no reasoning is needed, directly provide the final answer choice in square brackets.\n"
                "Example: the final answer is [C]\n\n"
            )
        elif self.args.dataset == 'pubmedqa':
            prompt = (
                "### Instructions:\n"
                "You are given a biomedical question with an abstract. Your task is to first decide whether the question requires detailed reasoning to answer correctly.\n"
                "If you determine that reasoning is necessary, provide a step-by-step explanation followed by the final answer choice enclosed in square brackets (e.g., [yes], [no], or [maybe]).\n"
                "If you believe the question can be answered directly without additional reasoning, simply provide the final answer choice in square brackets.\n\n"
                "### Input:\n{input}\n\n"
                "### Output:\n"
                "If reasoning is needed, explain your reasoning step by step, then provide the final answer choice in square brackets.\n"
                "If no reasoning is needed, directly provide the final answer choice in square brackets.\n"
                "Example: the final answer is [yes]\n\n"
            )
        elif self.args.dataset == 'headqa':
            prompt = (
                "### Instructions:\n"
                "You are given a multiple-choice question. Your task is to first decide whether the question requires detailed reasoning to answer correctly.\n"
                "If you determine that reasoning is necessary, provide a step-by-step explanation followed by the final answer choice enclosed in square brackets (e.g., [A], [B], [C], [D], or [E]).\n"
                "If you believe the question can be answered directly without additional reasoning, simply provide the final answer choice in square brackets.\n\n"
                "### Input:\n{input}\n\n"
                "### Output:\n"
                "If reasoning is needed, explain your reasoning step by step, then provide the final answer choice in square brackets.\n"
                "If no reasoning is needed, directly provide the final answer choice in square brackets.\n"
                "Example: the final answer is [C]\n\n"
            )
        elif self.args.dataset == 'medmcqa':
            prompt = (
                "### Instructions:\n"
                "You are given a medical question with multiple choices. Your task is to first decide whether the question requires detailed reasoning to answer correctly.\n"
                "If you determine that reasoning is necessary, provide a step-by-step explanation followed by the final answer choice enclosed in square brackets (e.g., [A], [B], [C], or [D]).\n"
                "If you believe the question can be answered directly without additional reasoning, simply provide the final answer choice in square brackets.\n\n"
                "### Input:\n{input}\n\n"
                "### Output:\n"
                "If reasoning is needed, explain your reasoning step by step, then provide the final answer choice in square brackets.\n"
                "If no reasoning is needed, directly provide the final answer choice in square brackets.\n"
                "Example: the final answer is [C]\n\n"
            )
        else:
            raise ValueError(f"Unsupported dataset for selective reasoning prompt: {self.args.dataset}")
        return prompt
    
    def get_examples(self):
        """Return a list of examples from the dataset with balanced labels."""
        examples = []
        # Group training data by label
        try:
            grouped = self.data['train'].groupby('label')
        except:
            grouped = self.data['test'].groupby('label')
        
        # Calculate examples needed per label
        num_labels = len(grouped)
        if self.args.num_examples % num_labels == 0:
            examples_per_label = self.args.num_examples // num_labels
        else:
            examples_per_label = self.args.num_examples // num_labels + 1 
        
        # Get balanced examples from each label type
        for label, group in grouped:
            # Get examples_per_label samples from this group
            for i in range(examples_per_label):
                example = f"Input: {group.iloc[i]['text']}\nOutput: {label}"
                examples.append(example)
                    
        return examples[:self.args.num_examples]

# Example usage:
if __name__ == "__main__":
    args = type('Args', (object,), {'dataset': 'medqa', "few_shot": True, "num_examples":7})  # Simulating args
    qa = QA(args)
    print(qa.get_prompt())
    # print(mlc.get_examples())
    pass
