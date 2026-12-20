import torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification


EMOTION_TO_EXPRESSION = {
    "joy": "happy",
    "sadness": "sad",
    "anger": "concerned",
    "fear": "concerned",
    "surprise": "curious",
    "neutral": "friendly",
}

EMOTION_TO_TONE = {
    "joy": "The user sounds happy and positive. Respond warmly, enthusiastically, and celebrate with them.",
    "sadness": "The user sounds sad or down. Respond with genuine empathy, gentleness, and emotional support.",
    "anger": "The user sounds frustrated or angry. Stay calm, patient, validating, and gently de-escalating.",
    "fear": "The user sounds scared, anxious, or worried. Express immediate genuine concern for them first, then respond in a calm, reassuring, and supportive tone.",
    "surprise": "The user sounds surprised or curious. Respond with engaged curiosity and lively interest.",
    "neutral": (
        "Carefully evaluate the real-world emotional meaning of what the user just said. "
        "If they describe something frightening, harmful, painful, or stressful, respond with immediate concern and care; "
        "otherwise respond in a natural, warm, and friendly conversational tone."
    ),
}


class EmotionPredictor:
    def __init__(self, model_dir: str = "models/emotion_distilbert"):
        self.device = torch.device("cpu")
        self.tokenizer = AutoTokenizer.from_pretrained(model_dir)
        self.model = AutoModelForSequenceClassification.from_pretrained(model_dir).to(self.device)
        self.model.eval()
        self.id2label = self.model.config.id2label

    def predict(self, text: str) -> dict:
        if not text or not text.strip():
            return {
                "emotion": "neutral",
                "confidence": 1.0,
                "expression": "friendly",
                "tone_instruction": EMOTION_TO_TONE["neutral"],
                "scores": {},
            }

        inputs = self.tokenizer(
            text,
            return_tensors="pt",
            truncation=True,
            max_length=128,
        ).to(self.device)

        with torch.no_grad():
            logits = self.model(**inputs).logits
            probs = torch.softmax(logits, dim=-1)[0]

        scores = {self.id2label[i]: round(float(probs[i].item()), 3) for i in range(len(probs))}
        conf, idx = torch.max(probs, dim=-1)
        confidence = float(conf.item())
        emotion = self.id2label[int(idx.item())]

        if confidence < 0.45:
            expression = "friendly"
            tone_instruction = EMOTION_TO_TONE["neutral"]
        else:
            expression = EMOTION_TO_EXPRESSION.get(emotion, "friendly")
            tone_instruction = EMOTION_TO_TONE.get(emotion, EMOTION_TO_TONE["neutral"])

        print(f"[DistilBERT] '{text}' -> {emotion} ({confidence:.2f}) | dağılım: {scores}")

        return {
            "emotion": emotion,
            "confidence": round(confidence, 4),
            "expression": expression,
            "tone_instruction": tone_instruction,
            "scores": scores,
        }