from src.common.contracts import ResponsePackage
from src.emotion.placeholder import predict_text_emotion_placeholder
from src.dialogue.placeholder import generate_reply_placeholder
from src.lip.placeholder import generate_audio_and_mouth_curve_placeholder


def process_user_text_pipeline(user_text: str) -> ResponsePackage:
    """
    Kullanıcıdan gelen metin girdisini baştan sona işleyerek avatar için
    hazır ResponsePackage sözleşmesini döndüren ana çalışma hattı.
    
    Adımlar:
    1. Girdi: Metin alınır.
    2. Duygu tanıma: Metinden duygu olasılıkları çıkarılır (RoBERTa yer tutucusu).
    3. Diyalog: Empatik cevap ve yüz ifadesi belirlenir (RAG/LLM yer tutucusu).
    4. TTS: Cevap test amaçlı sese çevrilir (Kokoro/Piper yer tutucusu).
    5. Dudak modeli: Ses genliğine göre 5 VRM kanalı hesaplanır (Dudak modeli yer tutucusu).
    6. Paketleme: Tarayıcının tek seferde oynatacağı ResponsePackage oluşturulur.
    """
    # 2. Adım: Duygu Analizi
    emotion_pred = predict_text_emotion_placeholder(user_text)

    # 3. Adım: Diyalog & Empatik Karar
    reply_text, decision = generate_reply_placeholder(emotion_pred)

    # 4. & 5. Adım: TTS Sesi ve Dudak Eğrisi
    audio_base64, mouth_curve = generate_audio_and_mouth_curve_placeholder(reply_text)

    # 6. Adım: Cevap Paketi Oluşturma
    response_package = ResponsePackage(
        reply_text=reply_text,
        audio_format="wav",
        audio_base64=audio_base64,
        detected_emotion=decision.top_emotion,
        confidence=decision.confidence,
        expression=decision.expression,
        mouth_curve=mouth_curve,
    )

    return response_package
