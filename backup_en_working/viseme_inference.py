import numpy as np
import torch
import torch.nn as nn
import librosa
from transformers import Wav2Vec2Config, Wav2Vec2Model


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
        # Model çıktı uzunluğuna (target_len) birebir hizala
        if len(rms) != target_len:
            x_old = np.linspace(0, 1, len(rms))
            x_new = np.linspace(0, 1, target_len)
            rms = np.interp(x_new, x_old, rms)

        # 95. yüzdelik ile normalize et, sessiz anları sıfıra kes (noise gate)
        ref = float(np.percentile(rms, 95)) + 1e-6
        norm = np.clip(rms / ref, 0.0, 1.0)
        gate = 0.09
        energy = np.where(norm < gate, 0.0, ((norm - gate) / (1.0 - gate)) ** 0.75)
        return energy.astype(np.float32)

    def predict_frames(self, audio_path: str):
        raw_audio, _ = librosa.load(audio_path, sr=self.sample_rate, mono=True)
        if len(raw_audio) == 0:
            return []

        # Model girişi için normalizasyon
        audio_norm = (raw_audio - raw_audio.mean()) / (raw_audio.std() + 1e-6)
        input_tensor = torch.from_numpy(audio_norm.astype(np.float32)).unsqueeze(0).to(self.device)

        with torch.no_grad():
            logits = self.model(input_tensor)
            probs = torch.softmax(logits, dim=-1).squeeze(0).cpu().numpy()  # (T, 6)

        num_frames = len(probs)
        energy = self._compute_rms_envelope(raw_audio, num_frames)

        # VRM çene yapısına uygun kanal kazançları (ih ünsüz de taşıdığı için daha düşük tutulur)
        gains = np.array([0.80, 0.35, 0.65, 0.60, 0.75], dtype=np.float32)  # aa, ih, ou, ee, oh
        weights = np.zeros((num_frames, 5), dtype=np.float32)

        for idx in range(num_frames):
            sil_prob = float(probs[idx, 0])
            # Sessizlik veya kapalı ünsüz (p/b/m) baskınsa ağız net kapanır
            if sil_prob > 0.48 or energy[idx] <= 0.01:
                continue

            speech_gate = max(0.0, 1.0 - sil_prob * 1.45)
            # Ham olasılıkları şişirmeden ses enerjisi ve kanal kazancıyla çarp
            v = probs[idx, 1:] * gains * speech_gate * energy[idx]
            # Çok küçük gürültü kanallarını temizle
            v[v < 0.07] = 0.0

            # VRM'de birden fazla viseme üst üste binip çeneyi açmasın diye toplamı sınırla
            total = float(v.sum())
            if total > 0.82:
                v *= 0.82 / total

            weights[idx] = v

        # Hafif [0.25, 0.50, 0.25] yumuşatma (titreşimi keser, kapanışı korur)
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

        # Konuşma bitiminde ağzın tamamen kapandığından emin olmak için son kareyi sıfırla
        frames.append({"time_ms": num_frames * 20, "aa": 0.0, "ih": 0.0, "ou": 0.0, "ee": 0.0, "oh": 0.0})
        return frames