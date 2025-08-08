from typing import List, Dict, Any
from parsers import TaskParsers
from metrics import MetricsUIE


class TaskEvaluator:
    def __init__(self):
        self.parsers = TaskParsers()
        self.metrics_uie = MetricsUIE()

    def parse_ner(self, text: str):
        return self.parsers.parse_ner(text)

    def parse_re(self, text: str):
        return self.parsers.parse_re(text)

    def parse_ee(self, text: str):
        return self.parsers.parse_ee(text)

    def parse_eet(self, text: str):
        return self.parsers.parse_eet(text)

    def parse_eea(self, text: str):
        return self.parsers.parse_eea(text)

    def calculate_metrics(self, predictions: List[str], labels: List[str], task: str, querys: List[str] = None) -> Dict[
        str, Any]:  # Return type updated
        """
        Calculate metrics for specified task

        Args:
            predictions: List of prediction strings
            labels: List of label strings
            task: Task type ('NER', 'RE', 'EE', 'EET', 'EEA')

        Returns:
            Dictionary with precision, recall, f1 scores, tp, fp, fn
        """
        return self.metrics_uie.calculate_metrics(predictions, labels, task, querys)

    def calculate_ee_combined_metrics(self, predictions: List[str], labels: List[str]) -> Dict[
        str, Any]:  # Return type updated
        """
        Calculate combined EE metrics (EET + EEA + Average)

        Args:
            predictions: List of prediction strings
            labels: List of label strings

        Returns:
            Dictionary with EET, EEA, and average metrics
        """
        return self.metrics_uie.calculate_ee_combined_metrics(predictions, labels)