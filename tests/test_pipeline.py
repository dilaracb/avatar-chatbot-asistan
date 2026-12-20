import base64
from src.pipeline import process_user_text_pipeline
from src.common.contracts import MELDSevenEmotion, AvatarExpression


def test_pipeline_joy_flow():
    """Mutlu bir metin girildiğinde joy duygusu ve happy avatar ifadesi dönmeli."""
    pkg = process_user_text_pipeline("I am so happy and excited to be on campus!")
    assert pkg.detected_emotion == MELDSevenEmotion.JOY
    assert pkg.expression == AvatarExpression.HAPPY
    assert pkg.confidence >= 0.50
    assert len(pkg.mouth_curve.frames) > 0


def test_pipeline_fear_flow():
    """Korku/kaygı içeren metinde fear ve reassuring avatar ifadesi dönmeli."""
    pkg = process_user_text_pipeline("I am really terrified and scared about getting lost.")
    assert pkg.detected_emotion == MELDSevenEmotion.FEAR
    assert pkg.expression == AvatarExpression.REASSURING
    assert len(pkg.mouth_curve.frames) > 0


def test_pipeline_audio_and_mouth_frames_validity():
    """Üretilen sesin geçerli Base64 olduğunu ve ağız kanallarının boş kalmadığını doğrular."""
    pkg = process_user_text_pipeline("Where is the university library?")
    # Base64 çözülebilmeli
    raw_audio = base64.b64decode(pkg.audio_base64)
    assert len(raw_audio) > 1000
    assert pkg.audio_format == "wav"

    # Ağız eğrisi geçerli süre ve kare taşımalı
    assert pkg.mouth_curve.duration_ms > 0
    assert pkg.mouth_curve.fps == 30
    assert len(pkg.mouth_curve.frames) == len([f for f in pkg.mouth_curve.frames if 0.0 <= f.aa <= 1.0])


def test_pipeline_full_json_export():
    """Tarayıcıya gidecek ResponsePackage nesnesinin eksiksiz serileştiğini doğrular."""
    pkg = process_user_text_pipeline("Hello campus assistant!")
    json_str = pkg.model_dump_json()
    assert "reply_text" in json_str
    assert "audio_base64" in json_str
    assert "mouth_curve" in json_str
