from enum import Enum
from typing import Dict, List
from pydantic import BaseModel, Field


class MELDSevenEmotion(str, Enum):
    """MELD veri setindeki 7 duygu sınıfı."""
    JOY = "joy"
    SADNESS = "sadness"
    ANGER = "anger"
    DISGUST = "disgust"
    FEAR = "fear"
    SURPRISE = "surprise"
    NEUTRAL = "neutral"


class AvatarExpression(str, Enum):
    """Avatarın takınacağı empatik yüz ifadeleri."""
    HAPPY = "happy"
    CARING = "caring"
    CALM = "calm"
    REASSURING = "reassuring"
    CURIOUS = "curious"
    FRIENDLY = "friendly"


# 1. Sözleşme: Tekil Duygu Tahmini (Metin veya Ses)
class EmotionPrediction(BaseModel):
    source: str = Field(..., description="Tahmin kaynağı: 'text' veya 'audio'")
    probabilities: Dict[MELDSevenEmotion, float] = Field(
        ..., description="7 MELD duygusu için 0.0 - 1.0 arası olasılıklar"
    )
    top_emotion: MELDSevenEmotion
    confidence: float = Field(..., ge=0.0, le=1.0)


# 2. Sözleşme: Birleştirilmiş Karar (Fused Decision)
class FusedDecision(BaseModel):
    top_emotion: MELDSevenEmotion
    confidence: float = Field(..., ge=0.0, le=1.0)
    expression: AvatarExpression = Field(
        ..., description="Empatik eşleme tablosuna göre seçilen avatar ifadesi"
    )

    @staticmethod
    def map_emotion_to_expression(emotion: MELDSevenEmotion, confidence: float) -> AvatarExpression:
        """
        Duygu ifade tablosu:
        - Güven < 0.50 -> friendly
        - joy -> happy
        - sadness -> caring
        - anger / disgust -> calm
        - fear -> reassuring
        - surprise -> curious
        - neutral -> friendly
        """
        if confidence < 0.50:
            return AvatarExpression.FRIENDLY

        mapping = {
            MELDSevenEmotion.JOY: AvatarExpression.HAPPY,
            MELDSevenEmotion.SADNESS: AvatarExpression.CARING,
            MELDSevenEmotion.ANGER: AvatarExpression.CALM,
            MELDSevenEmotion.DISGUST: AvatarExpression.CALM,
            MELDSevenEmotion.FEAR: AvatarExpression.REASSURING,
            MELDSevenEmotion.SURPRISE: AvatarExpression.CURIOUS,
            MELDSevenEmotion.NEUTRAL: AvatarExpression.FRIENDLY,
        }
        return mapping.get(emotion, AvatarExpression.FRIENDLY)


# 3. Sözleşme: Ağız Eğrisi (Mouth Curve)
class MouthFrame(BaseModel):
    """Sesin tek bir karesi (frame) için 5 VRM ağız kanalı katsayısı."""
    time_ms: float = Field(..., ge=0.0, description="Kare zaman damgası (ms)")
    aa: float = Field(0.0, ge=0.0, le=1.0)
    ih: float = Field(0.0, ge=0.0, le=1.0)
    ou: float = Field(0.0, ge=0.0, le=1.0)
    ee: float = Field(0.0, ge=0.0, le=1.0)
    oh: float = Field(0.0, ge=0.0, le=1.0)


class MouthCurve(BaseModel):
    fps: int = Field(30, description="Saniyedeki kare sayısı")
    duration_ms: float = Field(..., ge=0.0, description="Toplam ses süresi")
    frames: List[MouthFrame] = Field(..., description="Zaman serisi kareleri")


# 4. Sözleşme: Cevap Paketi (Frontend'e giden nihai paket)
class ResponsePackage(BaseModel):
    reply_text: str = Field(..., description="Avatarın söyleyeceği metin cevabı")
    audio_format: str = Field("wav", description="Ses formatı: wav veya mp3")
    audio_base64: str = Field(..., description="Ses verisinin Base64 hali")
    detected_emotion: MELDSevenEmotion
    confidence: float
    expression: AvatarExpression
    mouth_curve: MouthCurve
