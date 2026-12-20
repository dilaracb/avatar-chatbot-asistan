from typing import Dict
from src.common.contracts import (
    MELDSevenEmotion,
    AvatarExpression,
    FusedDecision,
    EmotionPrediction,
)

# 7 MELD duygusuna göre asistanın vereceği hazır İngilizce şablon cevaplar
CANNED_REPLIES: Dict[MELDSevenEmotion, str] = {
    MELDSevenEmotion.JOY: "I am so glad to hear that! How can I make your campus experience even better today?",
    MELDSevenEmotion.SADNESS: "I'm really sorry you're feeling down. Please remember I'm here to help you navigate campus life.",
    MELDSevenEmotion.ANGER: "I understand this is frustrating. Let's take a deep breath and solve this problem together.",
    MELDSevenEmotion.DISGUST: "That sounds very unpleasant. Let's see how we can fix this situation for you.",
    MELDSevenEmotion.FEAR: "Don't worry, stepping into campus life can be overwhelming, but you're not alone. I've got your back.",
    MELDSevenEmotion.SURPRISE: "That was unexpected! What else can I look up for you about the university?",
    MELDSevenEmotion.NEUTRAL: "Hello! Welcome to the campus assistant. How can I help you find your way around today?",
}


def generate_reply_placeholder(text_pred: EmotionPrediction) -> tuple[str, FusedDecision]:
    """
    Tespit edilen duyguya göre hazır cevap döner ve empatik ifadeyi belirler.
    Daha sonra burası RAG + LLM mimarisi ile değiştirilecektir.
    """
    emotion = text_pred.top_emotion
    confidence = text_pred.confidence

    # Sözleşmedeki empati eşleme kuralına göre avatar ifadesini seçiyoruz
    expression = FusedDecision.map_emotion_to_expression(emotion, confidence)
    decision = FusedDecision(top_emotion=emotion, confidence=confidence, expression=expression)

    reply_text = CANNED_REPLIES.get(emotion, CANNED_REPLIES[MELDSevenEmotion.NEUTRAL])
    return reply_text, decision
