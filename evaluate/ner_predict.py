import os

os.environ['CUDA_VISIBLE_DEVICES'] = '0'

import logging
from datetime import datetime
from dataclasses import dataclass
from typing import List
import pandas as pd
import torch
# from unsloth import FastLanguageModel
from datasets import load_dataset
from tqdm.auto import tqdm
import re


@dataclass
class Config:
    subset: str = "train"
    task: str = "NER"
    model_name: str = "quidangz/LLama-8B-Instruct-MultiTask-CE-v2"
    results_path: str = "/home/htsc/dev/namdp/llm_multitask_zero_shot/results"
    dataset_name: str = "quidangz/uie-unseen-data"
    max_seq_length: int = 2048
    max_new_tokens: int = 512


def setup_logging():
    os.makedirs('logs', exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    log_filename = f'logs/evaluation_{timestamp}.log'

    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(levelname)s - %(message)s',
        handlers=[
            logging.FileHandler(log_filename, encoding='utf-8'),
            logging.StreamHandler()
        ]
    )
    return logging.getLogger(__name__)


def preprocessing_text(text):
    text = re.sub(r'\s+([,.!?:;])', r'\1', text)

    text = re.sub(r"\s+", " ", text)

    return text.strip()


class Predictor:
    def __init__(self, config: Config):
        self.config = config
        self.logger = setup_logging()
        self.model = None
        self.tokenizer = None

    def load_model(self):
        self.logger.info(f"📥 Loading model {self.config.model_name}")

        from transformers import AutoTokenizer, AutoModelForCausalLM
        tokenizer = AutoTokenizer.from_pretrained(self.config.model_name)
        model = AutoModelForCausalLM.from_pretrained(
            self.config.model_name,
            torch_dtype="auto",
            device_map="cuda",
        )

        if tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.eos_token
            model.config.pad_token_id = model.config.eos_token_id

        self.model = model
        self.tokenizer = tokenizer
        self.logger.info(f"✅ Model loaded {self.config.model_name}")

    def create_prompt(self, text: str, schema: List[str]) -> str:
        return f"""Extract entities from the text **strictly using ONLY the provided Entity List** below and **MUST** strictly adhere to the output format.
Format output as '<entity tag>: <entity name>' and separated multiple entities by '|'. Return 'None' if no entities are identified.
Entity List: {schema}
Text: {preprocessing_text(text)}"""

    def predict(self, text: str, schema: List[str]) -> str:
        prompt = self.create_prompt(text, schema)
        messages = [
            {"role": "system", "content": "You are an expert in Named Entity Recognition (NER) task."},
            {"role": "user", "content": prompt}
        ]

        formatted_text = self.tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )

        model_inputs = self.tokenizer(formatted_text, return_tensors="pt").to(self.model.device)
        generated_ids = self.model.generate(**model_inputs, max_new_tokens=self.config.max_new_tokens)
        generated_ids = [output_ids[len(input_ids):] for input_ids, output_ids in
                         zip(model_inputs.input_ids, generated_ids)]

        return self.tokenizer.batch_decode(generated_ids, skip_special_tokens=True)[0]

    def run_evaluation(self):
        self.logger.info("🚀 Starting evaluation")

        # Setup
        self.load_model()
        os.makedirs(f"{self.config.results_path}/{self.config.task}", exist_ok=True)

        # Load dataset
        self.logger.info(f"📥 Loading dataset {self.config.dataset_name}")
        ds = load_dataset(self.config.dataset_name, split=self.config.subset).to_pandas()

        # Filter for NER task
        ner_data = ds[ds["task"] == self.config.task]
        datasets = ner_data['dataset'].unique()

        self.logger.info(f"📋 Found {len(datasets)} datasets: {datasets.tolist()}")

        for dataset_name in datasets:
            if dataset_name in ["ACE 2004", "ACE 2005_sample_15000", "AnatEM",
                                "bc2gm", "bc4chemd"]:
                continue
            try:
                self.logger.info(f"🔄 Processing: {dataset_name}")
                start_time = datetime.now()

                # Filter and clean data
                dataset_df = ner_data[ner_data["dataset"] == dataset_name]
                dataset_df = dataset_df[dataset_df["output"] != "None"].reset_index(drop=True)

                if len(dataset_df) == 0:
                    self.logger.warning(f"⚠️ No valid samples for {dataset_name}")
                    continue

                # Generate predictions
                predictions = []
                texts = dataset_df['content'].tolist()
                labels = dataset_df["output"].tolist()
                self.logger.info(f"🛢️ Schema for {dataset_name}: {dataset_df['schema'].unique()}")
                for _, row in tqdm(dataset_df.iterrows(), total=len(dataset_df), desc=dataset_name):
                    try:
                        schema = [s.strip() for s in row.get("schema", "").split(",") if s.strip()]
                        text = row.get("content", "")
                        prediction = self.predict(text, schema)
                        predictions.append(prediction)
                    except Exception as e:
                        self.logger.warning(f"Error in sample: {e}")
                        predictions.append("None")

                results_df = pd.DataFrame({"text": texts, "prediction": predictions, "ground_truth": labels})
                output_path = f"{self.config.results_path}/{self.config.task}/{dataset_name}.csv"
                results_df.to_csv(output_path, index=False)

                duration = (datetime.now() - start_time).total_seconds()
                self.logger.info(f"✅ {dataset_name} completed in {duration:.2f}s")

            except Exception as e:
                self.logger.error(f"❌ Error processing {dataset_name}: {e}")

        self.logger.info("🎉 All evaluations completed!")


if __name__ == "__main__":
    config = Config()
    Predictor(config).run_evaluation()
