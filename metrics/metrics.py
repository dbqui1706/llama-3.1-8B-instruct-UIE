from typing import List
from parsers import TaskParsers
import re


class MetricsUIE:

    def __init__(self):
        self.parsers = {
            'NER': TaskParsers.parse_ner,
            'RE': TaskParsers.parse_re,
            'EE': TaskParsers.parse_ee,
            'EET': TaskParsers.parse_eet,
            'EEA': TaskParsers.parse_eea
        }

    def _normal_punctuation_spacing(self, text: str) -> str:
        # Xử lý trường hợp đặc biệt: word + ' + s
        text = re.sub(r"(\w)\s*'\s*s\b", r"\1's", text)

        # Xử lý các trường hợp khác của dấu nháy đơn (contractions)
        text = re.sub(r"(\w)\s*'\s*(t|re|ve|ll|d|m)\b", r"\1'\2", text)

        # Loại bỏ khoảng trắng trước các dấu câu khác
        text = re.sub(r'\s+([,.!?;:"])', r'\1', text)

        # Loại bỏ khoảng trắng sau dấu nháy mở và trước dấu nháy đóng
        text = re.sub(r'"\s+', '"', text)
        text = re.sub(r'\s+"', '"', text)
        # Đảm bảo có space sau dấu phẩy
        text = re.sub(r',(?!\s)', ', ', text)
        # Loại bỏ multiple spaces
        text = re.sub(r'\s+', ' ', text)

        return text.strip()

    def calculate_metrics(self, predictions: List[str], labels: List[str], task: str, querys: List[str] = None):

        if task not in self.parsers:
            raise ValueError(f"Unsupported task: {task}")

        if len(predictions) != len(labels):
            raise ValueError(f"Length mismatch: predictions({len(predictions)}) vs labels({len(labels)})")

        parser = self.parsers[task]

        tp = fp = fn = 0
        for i, (pred_str, label_str, query) in enumerate(
                zip(predictions, labels, querys if querys else [None] * len(predictions))):
            try:
                pred_str = self._normal_punctuation_spacing(pred_str).lower()
                label_str = self._normal_punctuation_spacing(label_str).lower()
                # Parse
                if task == 'RE':
                    pred_set = parser(pred_str)
                    true_set = parser(label_str.replace(" -> ", ", "))
                else:
                    pred_set = parser(pred_str)
                    true_set = parser(label_str)

                # Convert to set if needed (fix cho RE parser)
                if not isinstance(pred_set, set):
                    pred_set = set(pred_set) if pred_set else set()
                if not isinstance(true_set, set):
                    true_set = set(true_set) if true_set else set()

                # Count sample
                tp += len(pred_set & true_set)
                fp += len(pred_set - true_set)
                fn += len(true_set - pred_set)
            except Exception as e:
                # print(
                #     i, pred_str, label_str
                # )
                continue

        # Calculate metrics
        precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0

        return {
            'precision': precision,
            'recall': recall,
            'f1': f1,
            'tp': tp,
            'fp': fp,
            'fn': fn
        }

    def calculate_ee_combined_metrics(self, predictions: List[str], labels: List[str]):
        if len(predictions) != len(labels):
            raise ValueError(f"Length mismatch: predictions({len(predictions)}) vs labels({len(labels)})")

        # Calculate EET metrics
        eet_metrics = self.calculate_metrics(predictions, labels, 'EET')

        # Calculate EEA metrics
        eea_metrics = self.calculate_metrics(predictions, labels, 'EEA')

        avg_precision = (eet_metrics['precision'] + eea_metrics['precision']) / 2
        avg_recall = (eet_metrics['recall'] + eea_metrics['recall']) / 2
        avg_f1 = (eet_metrics['f1'] + eea_metrics['f1']) / 2

        return {
            'EET': eet_metrics,
            'EEA': eea_metrics,
            'Average': {
                'precision': avg_precision,
                'recall': avg_recall,
                'f1': avg_f1
            }
        }