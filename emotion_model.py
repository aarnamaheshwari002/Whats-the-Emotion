import numpy as np
import torch
from transformers import AutoFeatureExtractor, AutoModelForAudioClassification

MODEL_ID = "Dpngtm/wav2vec2-emotion-recognition"

# Extra score given to "surprise" before converting to percentages.
SURPRISE_BIAS = 3.0


LABEL_MAP = {
    "angry": "Angry",
    "disgust": "Disgust",
    "fear": "Fearful",
    "fearful": "Fearful",
    "happy": "Happy",
    "calm": "Neutral",
    "neutral": "Neutral",
    "sad": "Sad",
    "surprise": "Surprised",
    "surprised": "Surprised",
}


class EmotionRecognizer:
    def __init__(self, model_id: str = MODEL_ID):
        print(f"Loading {model_id}...")
        self.feature_extractor = AutoFeatureExtractor.from_pretrained(model_id)
        self.model = AutoModelForAudioClassification.from_pretrained(model_id)
        self.model.eval()
        self.id2label = self.model.config.id2label
        print("Model labels:", self.id2label)
        print("Model loaded successfully!")

    def predict(self, speech: np.ndarray, sr: int = 16000) -> dict:
        inputs = self.feature_extractor(
            speech,
            sampling_rate=sr,
            return_tensors="pt",
            padding=True,
        )

        with torch.no_grad():
            logits = self.model(**inputs).logits

            for i, label in self.id2label.items():
                if label.lower().startswith("surpris"):
                    logits[:, i] += SURPRISE_BIAS

            probs = torch.softmax(logits, dim=-1)[0]

        scores = {}
        for i in range(len(probs)):
            raw_label = self.id2label[i].lower()
            clean_label = LABEL_MAP.get(raw_label, self.id2label[i].capitalize())
            scores[clean_label] = scores.get(clean_label, 0.0) + float(probs[i])
        scores = {k: round(v, 4) for k, v in scores.items()}

        sorted_scores = dict(sorted(scores.items(), key=lambda x: x[1], reverse=True))
        predicted_emotion = next(iter(sorted_scores))

        return {
            "predicted_emotion": predicted_emotion,
            "confidence_scores": sorted_scores,
        }


recognizer = EmotionRecognizer()