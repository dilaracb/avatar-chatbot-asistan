import re
from typing import Dict
from src.common.contracts import EmotionPrediction, MELDSevenEmotion

# 7 MELD duygusu için basit İngilizce anahtar kelime havuzu
EMOTION_KEYWORDS: Dict[MELDSevenEmotion, set] = {
    MELDSevenEmotion.JOY: {"happy", "great", "glad", "awesome", "excited", "good", "love", "wonderful", "yay"},
    MELDSevenEmotion.SADNESS: {"sad", "depressed", "unhappy", "lonely", "down", "crying", "miserable", "hurt"},
    MELDSevenEmotion.ANGER: {"angry", "mad", "furious", "hate", "annoyed", "irritated", "pissed"},
    MELDSevenEmotion.DISGUST: {"disgusting", "gross", "awful", "nasty", "terrible", "horrible", "yuck"},
    MELDSevenEmotion.FEAR: {"scared", "fear", "afraid", "nervous", "terrified", "worried", "anxious"},
    MELDSevenEmotion.SURPRISE: {"surprised", "wow", "shocked", "unexpected", "unbelievable", "omg"},
    MELDSevenEmotion.NEUTRAL: {"hello", "hi", "campus", "library", "where", "what", "how", "when", "information"},
}


def predict_text_emotion_placeholder(text: str) -> EmotionPrediction:
    """
    Basit anahtar kelime eşleştirmesi ile metinden duygu olasılıkları üretir.
    Daha sonra bu fonksiyon MELD üzerinde eğitilmiş RoBERTa modeliyle değiştirilecektir.
    """
    clean_text = text.lower()
    words = set(re.findall(r"\b\w+\b", clean_text))

    scores: Dict[MELDSevenEmotion, float] = {emotion: 0.05 for emotion in MELDSevenEmotion}

    matched_emotions = []
    for emotion, keywords in EMOTION_KEYWORDS.items():
        matched_count = len(words.intersection(keywords))
        if matched_count > 0:
            scores[emotion] += matched_count * 2.0
            matched_emotions.append(emotion)

    # Hiçbir kelime eşleşmediyse neutral ağırlığını artır
    if not matched_emotions:
        scores[MELDSevenEmotion.NEUTRAL] += 1.5

    # Skorları toplamı 1.0 olacak şekilde olasılığa normalize et
    total_score = sum(scores.values())
    probabilities = {emotion: round(score / total_score, 4) for emotion, score in scores.items()}

    # En yüksek skora sahip duyguyu ve güven oranını bul
    top_emotion = max(probabilities, key=probabilities.get)
    confidence = probabilities[top_emotion]

    return EmotionPrediction(
        source="text",
        probabilities=probabilities,
        top_emotion=top_emotion,
        confidence=confidence,
    )
