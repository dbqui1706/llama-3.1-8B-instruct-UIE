from evaluator import TaskEvaluator
import os
import pandas as pd
import warnings
warnings.filterwarnings('ignore')

path_pre = r"D:\\python-project\\llm-unsloth\\llama-mt-ce\\"

def example_ner():
    evaluator = TaskEvaluator()

    path_ner = path_pre + "NER"

    for file in os.listdir(path_ner):
        data = pd.read_csv(os.path.join(path_ner, file), encoding='utf-8')
        predictions = data['prediction'].str.lower().tolist()
        labels = data['ground_truth'].str.lower().tolist()

        metrics = evaluator.calculate_metrics(predictions, labels, 'NER')
        # evaluator.print_metrics_summary(metrics, 'RE')

        print(
            f"{'Dataset:':<5} {'_'.join(file.replace('.csv', '').replace("_predictions.csv", "").split('_')[:2]):<26} | {'f1-score:':<10} {metrics['f1'] * 100:.2f}% | "
            f"{'precision:':<10} {metrics['precision'] * 100:.2f}% | {'recall:':<10} {metrics['recall'] * 100:.2f}% | "
        )

def example_re():
    """Example RE evaluation"""
    evaluator = TaskEvaluator()
    path_re = path_pre + "RE"
    # result: Dict[str, list] = {
    #     "fewrel": [],
    #     "wiki": [],
    # }
    for file in os.listdir(path_re):
        data = pd.read_csv(os.path.join(path_re, file))
        predictions = data['prediction'].tolist()
        labels = data['ground_truth'].tolist()
        # texts = data['text'].tolist()  # Not used in metrics calculation, but can be useful for debugging

        metrics = evaluator.calculate_metrics(predictions, labels, 'RE', None)
        ds = file.replace(".csv", "").split('_')[0]

        # result[ds].append(metrics['f1'])
        print(
            f"{'Dataset:':<5}  {file.replace(".csv", "").replace("_predictions.csv", ""):<25} "
            f"| {'f1-score:':<10} {metrics['f1'] * 100:.2f}% | "
            f"{'precision:':<10} {metrics['precision'] * 100:.2f}% | {'recall:':<10} {metrics['recall'] * 100:.2f}% | "
        )

    # for ds, f1_scores in result.items():
    #     print(f"{ds} average f1-score: {sum(f1_scores) / len(f1_scores) * 100:.2f}%")
    # return metrics


def example_ee():
    evaluator = TaskEvaluator()

    path_ee = path_pre + "EE"

    for file in os.listdir(path_ee):
        data = pd.read_csv(os.path.join(path_ee, file), encoding='utf-8')
        predictions = data['prediction'].str.lower().tolist()
        labels = data['ground_truth'].str.lower().tolist()

        metrics = evaluator.calculate_ee_combined_metrics(predictions, labels)

        print(
            f"{'Dataset:':<5} {file.replace('.csv', "").replace("_predictions.csv", ""):<26} | "
            f"{'EET f1:':<10} {metrics['EET']['f1'] * 100:.2f}% | "
            f"{'EEA f1:':<10} {metrics['EEA']['f1'] * 100:.2f}% | "
        )

if __name__ == "__main__":
    print("NER".center(97, '-'))
    example_ner()
    print("RE".center(97, '-'))
    example_re()
    print("EE".center(97, '-'))
    example_ee()
