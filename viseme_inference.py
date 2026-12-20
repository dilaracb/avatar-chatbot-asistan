import numpy as np
import torch
import torch.nn as nn
import librosa
from transformers import Wav2Vec2Config, Wav2Vec2Model


# Türkçe karakter -> [aa, ih, ou, ee, oh] ağız şekli ve göreli süre ağırlığı
TR_VOWEL_VIS = {
    "a": (np.array([0.92, 0.00, 0.00, 0.08, 0.00], dtype=np.float32), 1.00),
    "â": (np.array([0.92, 0.00, 0.00, 0.08, 0.00], dtype=np.float32), 1.00),
    "e": (np.array([0.22, 0.08, 0.00, 0.78, 0.00], dtype=np.float32), 0.95),
    "ı": (np.array([0.08, 0.74, 0.00, 0.22, 0.00], dtype=np.float32), 0.90),
    "i": (np.array([0.00, 0.65, 0.00, 0.45, 0.00], dtype=np.float32), 0.90),
    "î": (np.array([0.00, 0.65, 0.00, 0.45, 0.00], dtype=np.float32), 0.95),
    "o": (np.array([0.10, 0.00, 0.25, 0.00, 0.85], dtype=np.float32), 1.00),
    "ö": (np.array([0.05, 0.00, 0.45, 0.12, 0.65], dtype=np.float32), 1.00),
    "u": (np.array([0.00, 0.00, 0.88, 0.00, 0.20], dtype=np.float32), 0.95),
    "û": (np.array([0.00, 0.00, 0.88, 0.00, 0.20], dtype=np.float32), 1.00),
    "ü": (np.array([0.00, 0.15, 0.82, 0.10, 0.15], dtype=np.float32), 0.95),
}

TR_BILABIAL = {"p", "b", "m"}
TR_LABIODENTAL = {"f", "v"}


def _tr_lower(text: str) -> str:
    return text.replace("I", "ı").replace("İ", "i").lower()


def _build_turkish_viseme_timeline(text: str) -> tuple[np.ndarray, np.ndarray]:
    """Türkçe metni her harfin dudak şekli (N, 5) ve göreli süre ağırlığına (N,) dönüştürür."""
    cleaned = _tr_lower(text)
    raw_items: list[tuple[str, np.ndarray | None, float]] = []

    for ch in cleaned:
        if ch in TR_VOWEL_VIS:
            vec, dur = TR_VOWEL_VIS[ch]
            raw_items.append(("vowel", vec.copy(), dur))
        elif ch == "ğ":
            # Yumuşak g kendinden önceki ünlüyü uzatır
            prev_vowel = next((v for kind, v, _ in reversed(raw_items) if kind == "vowel"), None)
            if prev_vowel is not None:
                raw_items.append(("vowel", prev_vowel.copy(), 0.70))
        elif ch in TR_BILABIAL:
            # p, b, m seslerinde dudaklar tam kapanır
            raw_items.append(("closed", np.zeros(5, dtype=np.float32), 0.52))
        elif ch in TR_LABIODENTAL:
            # f, v seslerinde alt dudak hafifçe üst dişlere yaklaşır
            raw_items.append(("cons", np.array([0.0, 0.32, 0.14, 0.14, 0.0], dtype=np.float32), 0.50))
        elif ch.isalpha():
            # Diğer ünsüzler komşu ünlünün dudak pozisyonunu kısmen taşır (co-articulation)
            raw_items.append(("coart", None, 0.44))
        elif ch in {" ", ",", ".", "!", "?", ";", ":"}:
            raw_items.append(("pause", np.zeros(5, dtype=np.float32), 0.35 if ch == " " else 0.75))

    if not raw_items:
        return np.zeros((0, 5), dtype=np.float32), np.zeros(0, dtype=np.float32)

    vectors = np.zeros((len(raw_items), 5), dtype=np.float32)
    durations = np.zeros(len(raw_items), dtype=np.float32)

    for i, (kind, vec, dur) in enumerate(raw_items):
        durations[i] = dur
        if vec is not None:
            vectors[i] = vec
        else:
            # Komşu ünlü harfleri bul ve ko-artikülasyon uygula
            prev_v = next((raw_items[j][1] for j in range(i - 1, -1, -1) if raw_items[j][0] == "vowel"), None)
            next_v = next((raw_items[j][1] for j in range(i + 1, len(raw_items)) if raw_items[j][0] == "vowel"), None)
            if prev_v is not None and next_v is not None:
                vectors[i] = (0.45 * prev_v + 0.55 * next_v) * 0.62
            elif next_v is not None:
                vectors[i] = next_v * 0.62
            elif prev_v is not None:
                vectors[i] = prev_v * 0.55

    cum_weights = np.cumsum(durations)
    if cum_weights[-1] > 0:
        cum_weights = cum_weights / cum_weights[-1]
    return vectors, cum_weights


class Wav2Vec2VisemeNet(nn.Module):
    def __init__(self, model_name="facebook/wav2vec2-base", num_classes=6):
        super().__init__()
        config = Wav2Vec2Config.from_pretrained(model_name)
        self.wav2vec2 = Wav2Vec2Model(config)
        hidden_size = config.hidden_size
        self.head = nn.Sequential(
            nn.Dropout(0.2),
            nn.Linear(hidden_size, 256),
            nn.GELU(),
            nn.Dropout(0.2),
            nn.Linear(256, num_classes),
        )

    def forward(self, input_values):
        outputs = self.wav2vec2(input_values=input_values)
        return self.head(outputs.last_hidden_state)


class VisemePredictor:
    def __init__(self, checkpoint_path="models/wav2vec2_viseme_model.pt"):
        if torch.backends.mps.is_available():
            self.device = torch.device("mps")
        else:
            self.device = torch.device("cpu")

        ckpt = torch.load(checkpoint_path, map_location=self.device, weights_only=False)
        self.model_name = ckpt.get("model_name", "facebook/wav2vec2-base")
        self.viseme_names = ckpt.get("viseme_names", ["sil", "aa", "ih", "ou", "ee", "oh"])
        self.sample_rate = ckpt.get("sample_rate", 16000)

        self.model = Wav2Vec2VisemeNet(
            model_name=self.model_name,
            num_classes=len(self.viseme_names),
        ).to(self.device)
        self.model.load_state_dict(ckpt["model_state_dict"])
        self.model.eval()
        print(f"Viseme modeli yüklendi | Cihaz: {self.device}")

    def _compute_rms_envelope(self, raw_audio: np.ndarray, target_len: int) -> np.ndarray:
        """Her 20 ms kare için gerçek ses şiddeti (0.0 - 1.0) zarfı çıkarır."""
        rms = librosa.feature.rms(
            y=raw_audio, frame_length=640, hop_length=320, center=True
        )[0]
        if len(rms) != target_len:
            x_old = np.linspace(0, 1, len(rms))
            x_new = np.linspace(0, 1, target_len)
            rms = np.interp(x_new, x_old, rms)

        ref = float(np.percentile(rms, 95)) + 1e-6
        norm = np.clip(rms / ref, 0.0, 1.0)
        gate = 0.09
        energy = np.where(norm < gate, 0.0, ((norm - gate) / (1.0 - gate)) ** 0.75)
        return energy.astype(np.float32)

    def predict_frames(self, audio_path: str, text: str = "", lang: str = "en"):
        raw_audio, _ = librosa.load(audio_path, sr=self.sample_rate, mono=True)
        if len(raw_audio) == 0:
            return []

        audio_norm = (raw_audio - raw_audio.mean()) / (raw_audio.std() + 1e-6)
        input_tensor = torch.from_numpy(audio_norm.astype(np.float32)).unsqueeze(0).to(self.device)

        with torch.no_grad():
            logits = self.model(input_tensor)
            probs = torch.softmax(logits, dim=-1).squeeze(0).cpu().numpy()  # (T, 6)

        num_frames = len(probs)
        energy = self._compute_rms_envelope(raw_audio, num_frames)

        # Türkçe kelime-fonem çizelgesini hazırla (yalnızca lang == "tr" ise)
        use_tr_lexical = (lang == "tr" and bool(text.strip()))
        tr_vectors = np.zeros((0, 5), dtype=np.float32)
        tr_cum = np.zeros(0, dtype=np.float32)
        active_indices = np.array([], dtype=np.int32)

        if use_tr_lexical:
            tr_vectors, tr_cum = _build_turkish_viseme_timeline(text)
            if len(tr_vectors) > 0:
                active_indices = np.where(energy > 0.015)[0]
                if len(active_indices) == 0:
                    use_tr_lexical = False
            else:
                use_tr_lexical = False

        # VRM çene yapısına uygun kanal kazançları: aa, ih, ou, ee, oh
        gains = np.array([0.80, 0.35, 0.65, 0.60, 0.75], dtype=np.float32)
        tr_gains = np.array([0.82, 0.52, 0.74, 0.68, 0.78], dtype=np.float32)
        weights = np.zeros((num_frames, 5), dtype=np.float32)

        first_active = int(active_indices[0]) if len(active_indices) > 0 else 0
        span_active = max(1, int(active_indices[-1]) - first_active + 1) if len(active_indices) > 0 else 1

        for idx in range(num_frames):
            sil_prob = float(probs[idx, 0])
            if energy[idx] <= 0.01:
                continue

            if use_tr_lexical:
                # Konuşma zaman çizelgesindeki konuma karşılık gelen Türkçe harf visemini bul
                rel_pos = np.clip((idx - first_active) / span_active, 0.0, 0.9999)
                phon_idx = int(np.searchsorted(tr_cum, rel_pos))
                phon_idx = min(phon_idx, len(tr_vectors) - 1)
                lexical_v = tr_vectors[phon_idx] * tr_gains

                # Akustik Wav2Vec2 tahminini Türkçe kelime haritasıyla birleştir (%65 Türkçe kelime + %35 akustik)
                acoustic_v = probs[idx, 1:] * gains
                v = (0.65 * lexical_v + 0.35 * acoustic_v) * energy[idx]
            else:
                if sil_prob > 0.48:
                    continue
                speech_gate = max(0.0, 1.0 - sil_prob * 1.45)
                v = probs[idx, 1:] * gains * speech_gate * energy[idx]

            v[v < 0.07] = 0.0
            total = float(v.sum())
            if total > 0.82:
                v *= 0.82 / total

            weights[idx] = v

        if num_frames >= 3:
            kernel = np.array([0.25, 0.50, 0.25], dtype=np.float32)
            for c in range(5):
                weights[:, c] = np.convolve(weights[:, c], kernel, mode="same")

        frames = []
        for idx in range(num_frames):
            w = weights[idx]
            frames.append({
                "time_ms": idx * 20,
                "aa": round(float(w[0]), 3),
                "ih": round(float(w[1]), 3),
                "ou": round(float(w[2]), 3),
                "ee": round(float(w[3]), 3),
                "oh": round(float(w[4]), 3),
            })

        frames.append({"time_ms": num_frames * 20, "aa": 0.0, "ih": 0.0, "ou": 0.0, "ee": 0.0, "oh": 0.0})
        return frames
