import re

def clean_predictions(predictions):
    cleaned_predictions = []
    for pred in predictions:
        cleaned = pred.strip()
        if cleaned.lower().startswith('assistant'):
            cleaned = cleaned[9:].strip()  # Remove "assistant"

        while cleaned.lower().startswith('assistant'):
            cleaned = cleaned[9:].strip()
        cleaned = cleaned.lstrip('\n\r\t ')

        # Remove any remaining role markers
        role_markers = ['user:', 'assistant:', 'system:', '<|assistant|>', '<|user|>', '<|system|>']
        for marker in role_markers:
            if cleaned.lower().startswith(marker.lower()):
                cleaned = cleaned[len(marker):].strip()

        # Remove space and puncation in firt
        cleaned = re.sub(r'^[\s\W]+', '', cleaned)
        cleaned_predictions.append(cleaned)

    return cleaned_predictions
