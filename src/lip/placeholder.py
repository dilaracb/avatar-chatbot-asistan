import io
import math
import wave
import base64
from typing import Tuple
from src.common.contracts import MouthCurve, MouthFrame


def generate_audio_and_mouth_curve_placeholder(
    text: str, fps: int = 30
) -> Tuple[str, MouthCurve]:
    """
    Verilen metnin uzunluğuna göre test amaçlı sentetik ses üretir (WAV)
    ve ses şiddetine göre ağız açıklığı (aa) eğrisini hesaplar.
    Daha sonra burası Piper/Kokoro TTS ve kendi dudak modelimizle değiştirilecektir.
    """
    sample_rate = 16000  # 16 kHz mono WAV
    # Metin uzunluğuna göre yaklaşık konuşma süresi (kelime başına ~0.35 saniye, en az 1 sn)
    word_count = max(1, len(text.split()))
    duration_sec = max(1.0, round(word_count * 0.35, 2))
    total_samples = int(sample_rate * duration_sec)

    # 1. Sentetik ses dalgası üretimi (440Hz ton, konuşma ritmini taklit eden genlik modülasyonu)
    audio_buffer = io.BytesIO()
    with wave.open(audio_buffer, "wb") as wav_file:
        wav_file.setnchannels(1)  # Mono
        wav_file.setsampwidth(2)  # 16-bit
        wav_file.setframerate(sample_rate)

        raw_frames = bytearray()
        for i in range(total_samples):
            t = float(i) / sample_rate
            # Konuşma dalgalanması hissi vermek için düşük frekanslı zarf (envelope)
            envelope = 0.5 * (1.0 + math.sin(2 * math.pi * 3.0 * t))
            # Taşıyıcı sinüs dalgası
            tone = math.sin(2 * math.pi * 440.0 * t)
            sample_val = int(envelope * tone * 16000)
            # 16-bit signed integer formatında paketleme
            raw_frames.extend(sample_val.to_bytes(2, byteorder="little", signed=True))

        wav_file.writeframes(raw_frames)

    audio_bytes = audio_buffer.getvalue()
    audio_base64 = base64.b64encode(audio_bytes).decode("utf-8")

    # 2. Ses şiddetine (genlik) dayalı ağız eğrisi (MouthCurve) hesaplama
    total_frames = int(duration_sec * fps)
    mouth_frames = []

    for frame_idx in range(total_frames):
        time_ms = round((frame_idx / fps) * 1000.0, 2)
        # İlgili zaman aralığındaki genliği ağız açıklığına (aa) dönüştürme
        t = frame_idx / fps
        amplitude = round(0.5 * (1.0 + math.sin(2 * math.pi * 3.0 * t)), 3)
        # Ağız kanalını ses şiddetine göre ayarla
        aa_val = min(1.0, max(0.0, amplitude))

        mouth_frames.append(
            MouthFrame(
                time_ms=time_ms,
                aa=aa_val,
                ih=0.0,
                ou=0.0,
                ee=0.0,
                oh=0.0,
            )
        )

    curve = MouthCurve(
        fps=fps,
        duration_ms=round(duration_sec * 1000.0, 2),
        frames=mouth_frames,
    )

    return audio_base64, curve
