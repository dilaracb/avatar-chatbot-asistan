import pytest
from pydantic import ValidationError
from src.common.contracts import (
    MELDSevenEmotion,
    AvatarExpression,
    EmotionPrediction,
    FusedDecision,
    MouthFrame,
    MouthCurve,
    ResponsePackage,
)


def test_empathy_mapping_rules():
    """Özetteki duygu ifade tablosunu ve 0.50 güven eşiğini doğrular."""
    # Güven skoru 0.50 veya üzerindeyken beklenen eşlemeler
    assert FusedDecision.map_emotion_to_expression(MELDSevenEmotion.JOY, 0.8) == AvatarExpression.HAPPY
    assert FusedDecision.map_emotion_to_expression(MELDSevenEmotion.SADNESS, 0.7) == AvatarExpression.CARING
    assert FusedDecision.map_emotion_to_expression(MELDSevenEmotion.ANGER, 0.9) == AvatarExpression.CALM
    assert FusedDecision.map_emotion_to_expression(MELDSevenEmotion.DISGUST, 0.6) == AvatarExpression.CALM
    assert FusedDecision.map_emotion_to_expression(MELDSevenEmotion.FEAR, 0.65) == AvatarExpression.REASSURING
    assert FusedDecision.map_emotion_to_expression(MELDSevenEmotion.SURPRISE, 0.55) == AvatarExpression.CURIOUS
    assert FusedDecision.map_emotion_to_expression(MELDSevenEmotion.NEUTRAL, 0.5) == AvatarExpression.FRIENDLY

    # Güven skoru 0.50'nin altındaysa duygu ne olursa olsun friendly olmalı
    assert FusedDecision.map_emotion_to_expression(MELDSevenEmotion.ANGER, 0.49) == AvatarExpression.FRIENDLY
    assert FusedDecision.map_emotion_to_expression(MELDSevenEmotion.FEAR, 0.10) == AvatarExpression.FRIENDLY


def test_mouth_frame_boundary_validation():
    """Ağız kanalı katsayılarının 0.0 - 1.0 sınırlarını aştığında hata verdiğini doğrular."""
    # Geçerli değerler sorunsuz çalışmalı
    valid_frame = MouthFrame(time_ms=33.3, aa=0.8, ih=0.1, ou=0.0, ee=0.5, oh=0.2)
    assert valid_frame.aa == 0.8

    # 1.0'dan büyük katsayı girilirse Pydantic ValidationError fırlatmalı
    with pytest.raises(ValidationError):
        MouthFrame(time_ms=0.0, aa=1.2)

    # Negatif katsayı girilirse hata vermeli
    with pytest.raises(ValidationError):
        MouthFrame(time_ms=0.0, aa=-0.1)


def test_full_response_package_serialization():
    """Frontend'e iletilecek nihai cevap paketinin eksiksiz oluştuğunu doğrular."""
    frames = [
        MouthFrame(time_ms=0.0, aa=0.0, ih=0.0, ou=0.0, ee=0.0, oh=0.0),
        MouthFrame(time_ms=33.3, aa=0.6, ih=0.1, ou=0.0, ee=0.2, oh=0.1),
    ]
    mouth_curve = MouthCurve(fps=30, duration_ms=66.6, frames=frames)

    package = ResponsePackage(
        reply_text="Hello! Welcome to the campus assistant.",
        audio_format="wav",
        audio_base64="UklGRiQAAABXQVZFZm10IBAAAAABAAEAQB8AAEAfAAABAAgAZGF0YQAAAAA=",
        detected_emotion=MELDSevenEmotion.NEUTRAL,
        confidence=0.85,
        expression=AvatarExpression.FRIENDLY,
        mouth_curve=mouth_curve,
    )

    # Sözleşme geçerli bir JSON çıktısına dönüşebilmeli
    json_data = package.model_dump_json()
    assert "reply_text" in json_data
    assert "mouth_curve" in json_data
