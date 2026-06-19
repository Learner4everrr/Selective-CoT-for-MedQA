import logging
from abc import ABC, abstractmethod
import re

class PromptBaseMethod(ABC):
    def __init__(self, args):
        self.args = args
        logging.info(f"model_name: {args.model}, model_id: {args.model_id}")
        self.model = self.args.model_class(self.args)


    def run(self, prompt, input):

        cur_prompt = prompt.format(input=input)
        resp, total_tokens, duration = self.model.generate(cur_prompt)

        resp = resp.split("\n")[0].split("#")[0].strip()
        return resp, total_tokens, duration

