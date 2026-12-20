import os
import re
import numpy as np
import torch
from transformers import AutoTokenizer, AutoModel
from pypdf import PdfReader

TR_ASCII_MAP = str.maketrans({
    "ç": "c", "Ç": "c",
    "ğ": "g", "Ğ": "g",
    "ı": "i", "İ": "i",
    "ö": "o", "Ö": "o",
    "ş": "s", "Ş": "s",
    "ü": "u", "Ü": "u",
})

STOPWORDS = {
    "the", "and", "for", "are", "who", "what", "when", "where", "which",
    "how", "does", "aku", "afyon", "kocatepe", "university", "department",
    "computer", "engineering", "bilgisayar", "muhendisligi", "bolumu",
    "is", "in", "on", "at", "of", "to", "a", "an", "his", "her", "their",
}

TURKISH_ROOTS = (
    "sinav", "kural", "duyuru", "fakulte", "bolum",
    "takvim", "tatil", "telafi", "personel", "kadro",
)

EN_TR_SYNONYMS = {
    "tourism": ["turizm"],
    "faculty": ["fakulte"],
    "announcement": ["duyuru"],
    "announcements": ["duyuru"],
    "latest": ["guncel", "duyuru"],
    "network": ["ag", "aglari"],
    "networks": ["ag", "aglari"],
    "lab": ["laboratuvar", "laboratuvari"],
    "midterm": ["ara", "sinav", "vize"],
    "final": ["yariyil", "sonu", "sinav"],
    "resit": ["butunleme"],
    "makeup": ["butunleme", "mazeret"],
    "holiday": ["tatil", "telafi"],
    "rescheduled": ["telafi"],
    "rule": ["kural"],
    "rules": ["kural"],
    "exam": ["sinav"],
    "exams": ["sinav"],
    "software": ["yazilimi", "yazilim"],
    "hardware": ["donanimi", "donanim"],
    "science": ["bilimleri", "bilim"],
    "guz": ["fall", "donem"],
    "fall": ["guz", "donem"],
    "bahar": ["spring", "donem"],
    "spring": ["bahar", "donem"],
    "takvim": ["calendar", "akademik"],
    "calendar": ["takvim", "akademik"],
    "ocak": ["january"],
    "january": ["ocak"],
    "tatil": ["ara", "yariyil", "somestr", "break"],
    "yariyil": ["ara", "tatil", "somestr"],
    "somestr": ["ara", "tatil", "yariyil"],
    "break": ["ara", "tatil", "yariyil"],
}


def extract_keywords(text: str) -> set[str]:
    norm = text.translate(TR_ASCII_MAP).lower()
    raw_tokens = re.findall(r"[a-z0-9]{2,}", norm)
    tokens: set[str] = set()
    for tok in raw_tokens:
        if tok not in STOPWORDS:
            tokens.add(tok)
            for root in TURKISH_ROOTS:
                if tok.startswith(root):
                    tokens.add(root)
        for syn in EN_TR_SYNONYMS.get(tok, []):
            if syn not in STOPWORDS:
                tokens.add(syn)
    return tokens


DEFAULT_SOURCE_LABELS = {
    "bilgisayar_akademik_kadro.txt": {
        "label_tr": "AKÜ Bilgisayar Mühendisliği akademik kadro kayıtları",
        "label_en": "AKU Computer Engineering academic staff records",
    },
    "bilgisayar_duyurular.txt": {
        "label_tr": "AKÜ Bilgisayar Mühendisliği bölümü duyuruları",
        "label_en": "AKU Computer Engineering department announcements",
    },
    "aku_2026_2027_takvim.txt": {
        "label_tr": "AKÜ 2026-2027 Akademik Takvimi",
        "label_en": "AKU 2026-2027 Academic Calendar",
    },
    "aku_2025_2026_takvim.txt": {
        "label_tr": "AKÜ 2025-2026 Akademik Takvimi (arşiv)",
        "label_en": "AKU 2025-2026 Academic Calendar (archive)",
    },
    "aku_kampus_ve_fakulteler.txt": {
        "label_tr": "AKÜ kampüs ve fakülte bilgileri",
        "label_en": "AKU campus and faculty information",
    },
    "aku_muhendislik_fakultesi.txt": {
        "label_tr": "AKÜ Mühendislik Fakültesi bilgileri",
        "label_en": "AKU Faculty of Engineering information",
    },
    "aku_sinav_kurallari.txt": {
        "label_tr": "AKÜ Eğitim-Öğretim ve Sınav Yönetmeliği",
        "label_en": "AKU Education and Examination Regulation",
    },
}


def build_source_meta(fname: str, raw_text: str) -> dict[str, str]:
    base_stem = os.path.splitext(fname)[0].replace("_", " ").strip()
    preset = DEFAULT_SOURCE_LABELS.get(fname, {})
    label_tr = preset.get("label_tr", f"AKÜ {base_stem} belgesi")
    label_en = preset.get("label_en", f"AKU {base_stem} document")

    head_lines = "\n".join(raw_text.splitlines()[:10])
    url_match = re.search(
        r"(?:Kaynak|Source)\s*:\s*(https?://\S+)",
        head_lines,
        flags=re.IGNORECASE,
    )
    url = url_match.group(1).strip().rstrip(".,);") if url_match else ""
    return {
        "label_tr": label_tr,
        "label_en": label_en,
        "url": url,
    }


class CampusRAGEngine:
    def __init__(
        self,
        kb_dir: str = "knowledge_base",
        model_name: str = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2",
    ):
        self.kb_dir = kb_dir
        self.device = torch.device("cpu")
        print(f"[RAG] Çok dilli embedding modeli yükleniyor: {model_name}")
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModel.from_pretrained(model_name).to(self.device)
        self.model.eval()

        self.chunks: list[dict] = []
        self.source_meta: dict[str, dict[str, str]] = {}
        self.embeddings: np.ndarray | None = None
        self.build_index()

    def _encode(self, texts: list[str], batch_size: int = 16) -> np.ndarray:
        """Metin listesini L2-normalize edilmiş vektörlere dönüştürür (Mean Pooling)."""
        all_vecs = []
        with torch.no_grad():
            for i in range(0, len(texts), batch_size):
                batch = texts[i : i + batch_size]
                inputs = self.tokenizer(
                    batch,
                    padding=True,
                    truncation=True,
                    max_length=256,
                    return_tensors="pt",
                ).to(self.device)

                outputs = self.model(**inputs)
                token_emb = outputs.last_hidden_state
                mask = inputs["attention_mask"].unsqueeze(-1).expand(token_emb.size()).float()
                pooled = torch.sum(token_emb * mask, dim=1) / torch.clamp(mask.sum(dim=1), min=1e-9)
                normed = torch.nn.functional.normalize(pooled, p=2, dim=1)
                all_vecs.append(normed.cpu().numpy())

        return np.vstack(all_vecs) if all_vecs else np.empty((0, 384), dtype=np.float32)

    def _make_chunk(self, source: str, text: str) -> dict:
        first_line = text.splitlines()[0] if text else ""
        heading_kw = extract_keywords(first_line) if first_line.startswith("#") else set()
        return {
            "source": source,
            "text": text,
            "keywords": extract_keywords(text),
            "heading_keywords": heading_kw,
        }

    def _chunk_text(self, text: str, source: str, max_chars: int = 420) -> list[dict]:
        """Başlıkları (###) koruyarak satır sınırlarından akıllı parçalama yapar."""
        text = text.replace("\r\n", "\n").strip()
        if not text:
            return []

        sections = re.split(r"\n(?=#{1,3}\s+)", text)
        results = []

        for sec in sections:
            sec = sec.strip()
            if not sec:
                continue

            if len(sec) <= max_chars:
                results.append(self._make_chunk(source, sec))
                continue

            sec_lines = [ln.strip() for ln in sec.splitlines() if ln.strip()]
            heading = sec_lines[0] if sec_lines and sec_lines[0].startswith("#") else ""
            body_lines = sec_lines[1:] if heading else sec_lines

            current: list[str] = [heading] if heading else []
            current_len = len(heading)

            for line in body_lines:
                added_len = len(line) + (1 if current else 0)
                if current and current_len + added_len > max_chars and not (len(current) == 1 and heading):
                    piece = "\n".join(current).strip()
                    if len(piece) > 25:
                        results.append(self._make_chunk(source, piece))
                    current = [heading, line] if heading else [line]
                    current_len = sum(len(x) for x in current) + len(current) - 1
                else:
                    current.append(line)
                    current_len += added_len

            if current:
                piece = "\n".join(current).strip()
                if len(piece) > 25:
                    results.append(self._make_chunk(source, piece))

        return results

    def _read_file(self, filepath: str) -> str:
        ext = os.path.splitext(filepath)[1].lower()
        if ext in {".txt", ".md"}:
            with open(filepath, "r", encoding="utf-8", errors="ignore") as f:
                return f.read()
        if ext == ".pdf":
            reader = PdfReader(filepath)
            pages = []
            for idx, page in enumerate(reader.pages, start=1):
                txt = (page.extract_text() or "").strip()
                if txt:
                    pages.append(f"[Sayfa {idx}]\n{txt}")
            return "\n\n".join(pages)
        return ""

    def build_index(self) -> int:
        """knowledge_base/ içindeki tüm .txt, .md ve .pdf dosyalarını tarayıp indeksler."""
        self.chunks = []
        self.source_meta = {}
        self.embeddings = None

        if not os.path.isdir(self.kb_dir):
            os.makedirs(self.kb_dir, exist_ok=True)
            print(f"[RAG] '{self.kb_dir}' klasörü oluşturuldu (şu an boş).")
            return 0

        supported = (".txt", ".md", ".pdf")
        files = sorted(
            f for f in os.listdir(self.kb_dir)
            if f.lower().endswith(supported) and not f.startswith(".")
        )

        for fname in files:
            fpath = os.path.join(self.kb_dir, fname)
            try:
                raw_text = self._read_file(fpath)
                self.source_meta[fname] = build_source_meta(fname, raw_text)
                file_chunks = self._chunk_text(raw_text, source=fname)
                self.chunks.extend(file_chunks)
            except Exception as exc:
                print(f"[RAG] Dosya okuma hatası ({fname}): {exc}")

        if self.chunks:
            texts = [c["text"] for c in self.chunks]
            self.embeddings = self._encode(texts)
            print(f"[RAG] İndeks hazır: {len(files)} dosya, {len(self.chunks)} bilgi parçası.")
        else:
            print("[RAG] İndekslenecek metin bulunamadı.")

        return len(self.chunks)

    def retrieve(self, query: str, top_k: int = 6, min_score: float = 0.32) -> list[dict]:
        """Vektör benzerliği, başlık eşleşmesi ve kaynak çeşitliliğini birleştirerek parça getirir."""
        if not query or not query.strip() or self.embeddings is None or len(self.chunks) == 0:
            return []

        q_vec = self._encode([query])[0].astype(np.float64)
        with np.errstate(divide="ignore", over="ignore", invalid="ignore"):
            dense_scores = self.embeddings.astype(np.float64) @ q_vec

        q_keywords = extract_keywords(query)
        hybrid_scores = dense_scores.copy()

        asks_past_2025 = "2025" in q_keywords
        if q_keywords:
            for idx, chunk in enumerate(self.chunks):
                h_overlap = len(q_keywords & chunk.get("heading_keywords", set()))
                b_overlap = len(q_keywords & chunk.get("keywords", set()))
                if h_overlap > 0:
                    hybrid_scores[idx] += min(0.28, h_overlap * 0.14)
                if b_overlap > 0:
                    hybrid_scores[idx] += min(0.21, b_overlap * 0.07)

                src_low = chunk["source"].lower()
                if not asks_past_2025:
                    if "2026_2027" in src_low or "2027" in chunk.get("keywords", set()):
                        hybrid_scores[idx] += 0.22
                    elif "2025_2026" in src_low:
                        hybrid_scores[idx] -= 0.20

        sorted_indices = np.argsort(hybrid_scores)[::-1]
        selected: list[int] = []
        deferred: list[int] = []
        source_counts: dict[str, int] = {}

        for idx in sorted_indices:
            score = float(hybrid_scores[idx])
            if score < min_score:
                break
            src = self.chunks[idx]["source"]
            if source_counts.get(src, 0) < 3:
                selected.append(int(idx))
                source_counts[src] = source_counts.get(src, 0) + 1
                if len(selected) == top_k:
                    break
            else:
                deferred.append(int(idx))

        if len(selected) < top_k:
            for idx in deferred:
                selected.append(idx)
                if len(selected) == top_k:
                    break

        hits = []
        for idx in selected:
            src = self.chunks[idx]["source"]
            meta = self.source_meta.get(src, build_source_meta(src, ""))
            hits.append(
                {
                    "source": src,
                    "source_label_tr": meta["label_tr"],
                    "source_label_en": meta["label_en"],
                    "source_url": meta["url"],
                    "text": self.chunks[idx]["text"],
                    "score": round(float(hybrid_scores[idx]), 3),
                }
            )

        if hits:
            summary = ", ".join(f"{h['source']}({h['score']})" for h in hits)
            print(f"[RAG] Eşleşen kaynaklar: {summary}")
        else:
            print("[RAG] Yeterince yakın belge bulunamadı (genel sohbet modu).")

        return hits

    def format_context(self, hits: list[dict], lang: str = "tr") -> str:
        if not hits:
            return ""
        blocks = []
        for h in hits:
            label = h.get("source_label_tr") if lang == "tr" else h.get("source_label_en")
            label = label or h["source"]
            blocks.append(f"[Kaynak: {label} | Dosya: {h['source']}]\n{h['text']}")
        return "\n\n---\n\n".join(blocks)
