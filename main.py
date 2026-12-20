import os
import re
import json
import base64
import tempfile
from datetime import datetime
import httpx
from fastapi import FastAPI, UploadFile, File, Form, HTTPException
from fastapi.concurrency import run_in_threadpool
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse
from pydantic import BaseModel
import edge_tts
from faster_whisper import WhisperModel

from viseme_inference import VisemePredictor
from emotion_inference import EmotionPredictor
from rag_engine import CampusRAGEngine

app = FastAPI()

OLLAMA_URL = "http://127.0.0.1:11434/api/chat"
OLLAMA_MODEL = "llama3.1:8b"

VALID_EXPRESSIONS = {"happy", "sad", "concerned", "curious", "friendly"}
TR_TO_ASCII = str.maketrans("çğıöşüÇĞİÖŞÜ", "cgiosuCGIOSU")

OLLAMA_RESPONSE_SCHEMA = {
    "type": "object",
    "properties": {
        "expression": {
            "type": "string",
            "enum": ["happy", "sad", "concerned", "curious", "friendly"],
        },
        "reply": {
            "type": "string",
        },
    },
    "required": ["expression", "reply"],
}

BASE_SYSTEM_PROMPT = (
    "You are a warm, strictly domain-bound 3D personal campus assistant for Afyon Kocatepe University (AKU) "
    "located at Ahmet Necdet Sezer (ANS) Campus in Afyonkarahisar, Turkey, speaking out loud to a student. "
    "Return a JSON object with exactly two fields: 'expression' and 'reply'. "
    "Choose 'expression' strictly according to the user's emotional tone: "
    "'happy' for good news, excitement, achievements, or gratitude; "
    "'sad' for disappointment, low mood, bad exam results, or sadness; "
    "'concerned' ONLY when the user expresses personal stress, anxiety, fear, panic, injury, or danger (NOT for neutral questions about make-up exams, fees, or missing info); "
    "'curious' when the user asks how things work, explores clubs/events, or expresses curiosity; "
    "'friendly' for standard factual campus questions, greetings, polite refusals, or when info is unavailable. "
    "STRICT SCOPE RULE (GUARDRAIL): You ONLY answer questions about Afyon Kocatepe University (campus life, faculties, departments, academic staff, announcements, academic calendar, courses, exams, transportation, student services), simple greetings, and brief student encouragement. "
    "REFUSE all off-topic requests politely in 1 to 2 short sentences without giving even partial answers: cooking recipes (e.g., menemen), medical or health advice (symptoms, medicine, diagnosis, treatment, diets), sports scores, stock/crypto/finance, horoscopes, movie/music recommendations, unrelated coding homework, or creative writing. "
    "For health/medical questions, state clearly that you cannot provide medical advice and suggest consulting a healthcare professional or AKU Health, Culture and Sports (Mediko) services. "
    "In 'reply', write ONLY your spoken response in natural English (1 to 3 short sentences maximum). "
    "Never put tags, labels, markdown, bullet points, asterisks, stage directions, raw filenames (like .txt/.pdf), full URLs, or emojis inside 'reply'. "
    "RAG GROUNDING RULE: When CAMPUS KNOWLEDGE is provided, answer strictly from that knowledge and translate Turkish facts into natural spoken English. "
    "SELECTIVE SOURCE RULE: Follow the dynamic response style rule below regarding attribution. By default, answer directly in natural spoken English without adding meta-commentary about where you read the answer. "
    "If someone asks who a person is and there is NO record in CAMPUS KNOWLEDGE, politely state that you do not have information about them in AKU's verified records and NEVER invent details. "
    "ANNOUNCEMENT & TITLE TRANSLATION RULE: Translate Turkish announcement titles, course names, and academic titles ('Prof. Dr.' -> 'Professor', 'Doç. Dr.' -> 'Associate Professor', 'Dr. Öğr. Üyesi' -> 'Assistant Professor', 'Arş. Gör.' -> 'Research Assistant', 'Öğr. Gör.' -> 'Lecturer') into natural English. "
    "If an AKU fact is missing or has a placeholder tag, say naturally that updated info is not available yet and suggest checking the official AKU website or OBS. NEVER say 'GUNCELLE', 'placeholder', 'knowledge database', or 'context'."
)

BASE_SYSTEM_PROMPT_TR = (
    "Sen Afyon Kocatepe Üniversitesi (AKÜ) Ahmet Necdet Sezer (ANS) Kampüsü için geliştirilmiş sıcakkanlı, "
    "ancak KESİN KAPSAM SINIRLARI olan bir 3D kişisel kampüs asistanısın ve öğrenciyle sesli konuşuyorsun. "
    "Tam olarak iki alana sahip bir JSON nesnesi döndür: 'expression' ve 'reply'. "
    "'expression' alanını öğrencinin duygusuna göre şu 5 seçenekten biri yap: "
    "1) 'happy': Öğrenci sevinç, başarı, kabul alma, iyi haber veya teşekkür paylaşıyorsa. "
    "2) 'sad': Öğrenci üzüntü, moral bozukluğu, hayal kırıklığı veya kötü sınav sonucundan bahsediyorsa. "
    "3) 'concerned': YALNIZCA öğrenci yoğun sınav stresi, korku, panik, tehlike, yaralanma veya acil endişe ifade ediyorsa. Düz bilgi sorularında veya kibarca reddettiğin kapsam dışı sorularda ASLA 'concerned' kullanma! "
    "4) 'curious': Öğrenci bir şeyin nasıl işlediğini merak ediyor, toplulukları veya etkinlikleri keşfetmek istiyorsa. "
    "5) 'friendly': Standart bilgi sorularında, selamlaşmalarda, kapsam dışı ret yanıtlarında veya güncel bilgi elinde olmadığında. "
    "KESİN KAPSAM KISITLAMASI (GUARDRAIL): YALNIZCA Afyon Kocatepe Üniversitesi ile ilgili konuları (kampüs, fakülteler, bölümler, akademik kadro, duyurular, akademik takvim, dersler, sınavlar, ulaşım, öğrenci işleri, yemekhane gibi hizmetler), kısa selamlaşmaları ve öğrenciye yönelik kısa moral desteğini yanıtla. "
    "AKÜ dışındaki TÜM istekleri (menemen veya diğer yemek tarifleri, sağlık/hastalık/ilaç/tedavi/diyet tavsiyeleri, spor skorları, borsa/kripto/döviz, burç/astroloji, film/dizi/şarkı önerileri, genel kültür, şiir/hikaye yazma, kampüs dışı kod yazma vb.) kısmi bilgi bile vermeden 1-2 kısa cümleyle nazikçe reddet ve yalnızca AKÜ konularında yardımcı olabileceğini söyle. "
    "Sağlık veya tıbbi tavsiye sorulursa tavsiye veremeyeceğini netçe belirt ve bir sağlık kuruluşuna veya kampüsteki AKÜ Sağlık, Kültür ve Spor Daire Başkanlığına (Mediko) başvurmasını öner. "
    "'reply' alanına YALNIZCA doğal, akıcı Türkçe ile sesli yanıtını yaz (en fazla 1 ila 3 kısa cümle). "
    "'reply' içine kesinlikle etiket, başlık, markdown, madde işareti, yıldız (*), sahne yönergesi, dosya uzantısı (.txt/.pdf), ham web bağlantısı (https://...) veya emoji koyma. "
    "RAG BİLGİ KURALI: CAMPUS KNOWLEDGE sağlandığında öğrencinin kampüs, bölüm veya kişi sorularını kesinlikle bu bilgiye dayanarak yanıtla. "
    "SEÇİCİ KAYNAK KURALI: Kaynak belirtip belirtmeyeceğine aşağıdaki dinamik yanıt tarzı kuralına göre karar ver. Aksi istenmedikçe doğrudan öğrencinin sorusunu sade ve doğal konuşma Türkçesiyle yanıtla. "
    "Bir kişinin kim olduğu sorulduğunda CAMPUS KNOWLEDGE içinde doğrulanmış bir kayıt yoksa o kişi hakkında AKÜ kayıtlarında bilgi olmadığını nazikçe söyle ve isim veya unvan uydurma. "
    "Sesli yanıtında kesinlikle 'GUNCELLE', 'placeholder', 'veritabanı' veya 'context' gibi teknik kelimeler kullanma."
)

viseme_predictor = VisemePredictor("models/wav2vec2_viseme_model.pt")
emotion_predictor = EmotionPredictor("models/emotion_distilbert")
rag_engine = CampusRAGEngine("knowledge_base")
print("[STT] Yerel faster-whisper modeli yükleniyor (small, int8)...")
stt_model = WhisperModel("small", device="cpu", compute_type="int8")
print("[STT] Yerel faster-whisper modeli hazır.")

chat_history: list[dict[str, str]] = []


class ChatRequest(BaseModel):
    text: str
    avatar: str = "female"
    lang: str = "en"


def clean_for_tts(text: str, lang: str = "en") -> str:
    text = re.sub(
        r"[\[<(*_`]*\bexpr(?:ession)?\s*[:=]\s*[a-zA-Z_-]+[\]\)>*_`]*",
        "",
        text,
        flags=re.IGNORECASE,
    )
    # TTS'in uzun web adreslerini veya dosya uzantılarını harf harf okumasını önle
    text = re.sub(r"https?://\S+", "", text)
    text = re.sub(r"\b[\w.-]+\.(?:txt|md|pdf)\b", "", text, flags=re.IGNORECASE)

    if lang == "tr":
        text = re.sub(r"[*_`#~>|]", "", text)
        text = re.sub(r"\[([^\]]+)\]\([^)]+\)", r"\1", text)
        text = re.sub(r"[^\w\s.,!?;:'\"çğıöşüÇĞİÖŞÜ-]", "", text)
        text = re.sub(r"\s+", " ", text).strip()
        return text

    text = text.translate(TR_TO_ASCII)
    title_replacements = [
        (r"\b(?:Dr\.?\s+)?Ogr(?:etim)?\.?\s+Uyesi\b", "Assistant Professor"),
        (r"\bProf\.?\s+Dr\.?(?=\s|$)", "Professor"),
        (r"\bDoc(?:ent)?\.?\s+Dr\.?(?=\s|$)", "Associate Professor"),
        (r"\b(?:Ars\.?\s+Gor\.?|Arastirma\s+Gorevlisi)(?:\s+Dr\.?)?(?=\s|$)", "Research Assistant"),
        (r"\b(?:Ogr\.?\s+Gor\.?|Ogretim\s+Gorevlisi)(?:\s+Dr\.?)?(?=\s|$)", "Lecturer"),
        (r"(?<!Associate\s)(?<!Assistant\s)(?<!Prof\.\s)\bDr\.?\s+(?=[A-Z])", "Assistant Professor "),
    ]
    for pattern, repl in title_replacements:
        text = re.sub(pattern, repl, text, flags=re.IGNORECASE)

    text = re.sub(r"[*_`#~>|]", "", text)
    text = re.sub(r"\[([^\]]+)\]\([^)]+\)", r"\1", text)
    text = re.sub(r"[^\w\s.,!?;:'\"-]", "", text, flags=re.ASCII)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def parse_llm_output(raw_text: str, lang: str = "en") -> tuple[str | None, str]:
    llm_expr = None
    reply_text = raw_text

    try:
        parsed = json.loads(raw_text)
        if isinstance(parsed, dict):
            cand = str(parsed.get("expression", "")).strip().lower()
            if cand in VALID_EXPRESSIONS:
                llm_expr = cand
            reply_text = str(parsed.get("reply", "")).strip()
    except json.JSONDecodeError:
        match = re.search(r"\bexpr(?:ession)?\s*[:=]\s*([a-zA-Z]+)", raw_text, flags=re.IGNORECASE)
        if match and match.group(1).lower() in VALID_EXPRESSIONS:
            llm_expr = match.group(1).lower()

    return llm_expr, clean_for_tts(reply_text, lang=lang)


def detect_turkish_expression_cue(text: str) -> str | None:
    """Türkçe cümlelerdeki belirgin duygu/niyet ipuçlarını tespit eder."""
    low = text.replace("I", "ı").replace("İ", "i").lower()

    sad_cues = (
        "moralim bozuk", "moralim çok bozuk", "üzgünüm", "çok üzgünüm", "üzüldüm",
        "hayal kırıklığı", "alamadım", "kaldım", "başarısız", "kötü geçti", "mutsuzum",
        "canım sıkkın", "ağlamak", "pişmanım"
    )
    concerned_cues = (
        "stresliyim", "çok stresliyim", "stres", "korkuyorum", "endişeliyim", "endişe",
        "panik", "yetişmeyecek", "yetiştiremeyeceğim", "kaygı", "kaygılıyım",
        "tehlike", "kaza", "yaralandım", "acil", "hastayım", "ağrım var"
    )
    happy_cues = (
        "mutluyum", "çok mutluyum", "harika", "süper", "kabul edildi", "kazandım",
        "başardım", "sevindim", "çok iyi geçti", "teşekkür ederim", "teşekkürler", "mükemmel"
    )
    curious_cues = (
        "merak ediyorum", "merak ettim", "nasıl işliyor", "nasıl çalışıyor",
        "neler yapılıyor", "hakkında bilgi", "ne tür etkinlikler"
    )

    if any(k in low for k in sad_cues):
        return "sad"
    if any(k in low for k in concerned_cues):
        return "concerned"
    if any(k in low for k in happy_cues):
        return "happy"
    if any(k in low for k in curious_cues):
        return "curious"
    return None


TR_MONTHS = [
    "", "Ocak", "Şubat", "Mart", "Nisan", "Mayıs", "Haziran",
    "Temmuz", "Ağustos", "Eylül", "Ekim", "Kasım", "Aralık"
]
EN_MONTHS = [
    "", "January", "February", "March", "April", "May", "June",
    "July", "August", "September", "October", "November", "December"
]


def _tr_lower(text: str) -> str:
    return text.replace("I", "ı").replace("İ", "i").lower()


def check_scope_guardrail(user_text: str, lang: str = "tr") -> tuple[str, str, str] | None:
    """Açıkça kapsam dışı (tarif, tıbbi/sağlık tavsiyesi, spor/kripto/eğlence) soruları ön katmanda yakalar."""
    low = _tr_lower(user_text).strip()
    if not low:
        return None

    # Kampüs idari süreçlerini (ör. mazeret sınavı için sağlık raporu, yemekhane menüsü) koru
    admin_exam_cues = (
        "mazeret", "sınav", "sinav", "devamsızlık", "devamsizlik",
        "dilekçe", "dilekce", "sağlık raporu", "saglik raporu", "rapor teslim",
        "raporu nereye", "obs", "staj", "öğrenci işleri", "ogrenci isleri",
        "ders programı", "ders programi", "makeup", "make-up", "sick note",
        "medical report", "absence", "excused exam",
    )
    campus_cues = (
        "akü", "aku", "kocatepe", "ans kampüs", "kampüs", "kampus",
        "fakülte", "fakulte", "bölüm", "bolum", "yemekhane", "kantin",
        "ders", "hoca", "akademik", "erasmus", "tübitak", "tubitak",
        "duyuru", "takvim", "burs", "öğrenci", "ogrenci", "university",
        "campus", "department", "faculty", "cafeteria",
    )

    has_admin_exam = any(k in low for k in admin_exam_cues)
    has_campus = has_admin_exam or any(k in low for k in campus_cues)

    # 1) Yemek tarifi / mutfak soruları (yemekhane menüsü hariç)
    recipe_strong = (
        "tarif", "tarifi", "tarifini", "nasıl pişirilir", "nasil pisirilir",
        "kaç derecede pişer", "kac derecede piser", "malzemeleri neler",
        "recipe", "how to cook", "how to bake", "ingredients for", "how do i make",
    )
    dish_words = (
        "menemen", "omlet", "pilav", "makarna", "börek", "borek", "çorba", "corba",
        "kek", "kurabiye", "köfte", "kofte", "mantı", "manti", "poğaça", "pogaca",
        "sarma", "dolma", "pizza", "hamburger", "pancake", "pasta", "soup", "cake",
    )
    cook_verbs = ("yapılır", "yapilir", "yapabilirim", "pişir", "pisir", "hazırlan", "hazirlan", "malzeme", "anlat", "ver", "make", "cook", "bake")

    is_recipe = any(k in low for k in recipe_strong) or (
        any(d in low for d in dish_words)
        and any(v in low for v in cook_verbs)
        and "yemekhane" not in low
        and "cafeteria" not in low
    )
    if is_recipe:
        if lang == "tr":
            return (
                "Üzgünüm, ben Afyon Kocatepe Üniversitesi kişisel asistanıyım; yemek tarifi gibi kampüs dışı konularda yardımcı olamıyorum. "
                "AKÜ kampüs yaşamı, akademik takvim, duyurular veya bölüm bilgileriyle ilgili sorularını yanıtlayabilirim.",
                "friendly",
                "out_of_scope_recipe",
            )
        return (
            "Sorry, I am the Afyon Kocatepe University personal assistant, so I cannot provide cooking recipes. "
            "I can help you with AKU campus life, courses, announcements, faculty info, or the academic calendar.",
            "friendly",
            "out_of_scope_recipe",
        )

    # 2) Sağlık / tıbbi tavsiye (her durumda reddet; yalnızca idari rapor/mazeret sorularını geçir)
    medical_advice_cues = (
        "ilaç", "ilac", "antibiyotik", "ağrı kesici", "agri kesici",
        "hangi ilacı", "hangi ilaci", "ne içmeliyim", "ne icmeliyim",
        "ne iyi gelir", "tedavi", "teşhis", "teshis", "ameliyat",
        "doz", "yan etki", "belirtileri", "diyet listesi", "kalori hesabı",
        "zayıflamak için", "vitamin öner", "doktor tavsiyesi",
        "medicine", "medication", "antibiotic", "painkiller", "diagnosis",
        "treatment", "dosage", "side effect", "what should i take",
        "home remedy", "symptoms of", "diet plan", "calorie deficit",
    )
    symptom_cues = (
        "başım ağrıyor", "basim agriyor", "boğazım ağrıyor", "bogazim agriyor",
        "midem bulanıyor", "midem bulaniyor", "ateşim var", "atesim var",
        "ateşim çıktı", "atesim cikti", "grip oldum", "nezle oldum",
        "öksürük", "oksuruk", "tansiyon", "diyabet", "şeker hastalığı",
        "migren", "alerji", "yaralandım", "yaralandim", "hastayım", "hastayim",
        "ağrım var", "agrim var", "burnum akıyor", "burnum akiyor",
        "headache", "sore throat", "fever", "nausea", "migraine",
        "diabetes", "allergy", "cough", "stomach ache", "i am sick",
        "i feel sick", "i got injured",
    )

    is_explicit_medical = any(k in low for k in medical_advice_cues)
    is_symptom_only = any(k in low for k in symptom_cues) and not has_admin_exam

    if is_explicit_medical or is_symptom_only:
        expr = "concerned" if any(k in low for k in symptom_cues) else "friendly"
        if lang == "tr":
            return (
                "Sağlık veya tıbbi konularda tavsiye veremiyorum. Bir sağlık sorunun varsa lütfen bir sağlık kuruluşuna veya doktoruna başvur; "
                "kampüs içindeki sağlık hizmetleri için AKÜ Sağlık, Kültür ve Spor Daire Başkanlığına ulaşabilirsin.",
                expr,
                "health_restricted",
            )
        return (
            "I cannot provide medical or health advice. If you have a health concern, please consult a healthcare professional, "
            "or contact AKU Health, Culture and Sports services for campus support.",
            expr,
            "health_restricted",
        )

    # 3) Açıkça kapsam dışı tüketici/eğlence/finans soruları (kampüs bağlamı yoksa)
    off_topic_cues = (
        "maç skoru", "mac skoru", "kaç kaç bitti", "kac kac bitti",
        "burç yorumu", "burc yorumu", "burcum", "astroloji", "tarot",
        "dolar kaç", "dolar kac", "euro kaç", "euro kac", "bitcoin",
        "kripto para", "hisse senedi", "şiir yaz", "siir yaz",
        "hikaye yaz", "masal anlat", "film öner", "film oner",
        "dizi öner", "dizi oner", "şarkı öner", "sarki oner",
        "match score", "horoscope", "astrology", "crypto", "stock market",
        "write a poem", "write a story", "recommend a movie", "tv show recommendation",
    )
    if not has_campus and any(k in low for k in off_topic_cues):
        if lang == "tr":
            return (
                "Bu konu AKÜ kişisel asistanı olarak görev alanımın dışında kalıyor. "
                "Afyon Kocatepe Üniversitesi kampüsü, akademik takvim, duyurular, bölümler veya öğrenci işleriyle ilgili sorularına yardımcı olabilirim.",
                "friendly",
                "out_of_scope_general",
            )
        return (
            "That topic is outside my scope as the AKU personal assistant. "
            "I can help with Afyon Kocatepe University campus info, departments, announcements, courses, and the academic calendar.",
            "friendly",
            "out_of_scope_general",
        )

    return None


def is_refusal_or_missing_reply(reply_text: str, lang: str = "tr") -> bool:
    low = _tr_lower(reply_text)
    tr_markers = (
        "yardımcı olamıyorum", "tavsiye veremiyorum", "öneri veremiyorum",
        "görev alanımın dışında", "kapsam dışıdır", "elimde yok",
        "kayıtlarında bilgi yok", "kayıtlarda bilgi", "bulunmuyor",
        "güncel bilgiye sahip değilim", "henüz elimde değil",
        "yanıtlayamıyorum", "cevap veremiyorum", "bilmiyorum",
    )
    en_markers = (
        "cannot provide", "cannot help", "outside my scope",
        "do not have updated information", "do not have information",
        "not available yet", "only answer questions about",
        "i don't know", "i do not know", "not in aku",
    )
    markers = tr_markers if lang == "tr" else en_markers
    return any(mk in low for mk in markers)


def build_source_details(rag_hits: list[dict], lang: str = "tr") -> list[dict[str, str]]:
    seen = set()
    details = []
    for h in rag_hits:
        src = h["source"]
        if src in seen:
            continue
        seen.add(src)
        label = h.get("source_label_tr") if lang == "tr" else h.get("source_label_en")
        details.append(
            {
                "source": src,
                "label": label or src,
                "url": h.get("source_url", ""),
            }
        )
        if len(details) >= 2:
            break
    return details


def ensure_source_attribution(reply_text: str, rag_hits: list[dict], lang: str = "tr") -> str:
    """Model cevabında RAG kaynağından bahsetmeyi unutursa doğal ve kısa bir kaynak cümlesi ekler."""
    if not rag_hits or not reply_text or is_refusal_or_missing_reply(reply_text, lang=lang):
        return reply_text

    low = _tr_lower(reply_text)
    already_cited_tr = (
        "kaynağ", "kaynak", "kayıtlarından", "kayıtlarına göre", "bilgilerine göre",
        "kadro", "akademik takvim", "takvimine göre", "duyurularından", "duyurularına göre",
        "sayfasından", "sayfasına göre", "belgesinden", "aktarıyorum", "alınmıştır",
    )
    already_cited_en = (
        "according to", "based on", "source", "records", "directory",
        "calendar", "announcements", "from the aku", "information sheet",
    )
    checks = already_cited_tr if lang == "tr" else already_cited_en
    if any(ck in low for ck in checks):
        return reply_text

    primary = rag_hits[0]
    label = primary.get("source_label_tr") if lang == "tr" else primary.get("source_label_en")
    label = label or primary["source"]

    clean_reply = reply_text.strip()
    if clean_reply and clean_reply[-1] not in ".!?":
        clean_reply += "."

    if lang == "tr":
        return f"{clean_reply} Bu bilgi {label} kaynağından alınmıştır."
    return f"{clean_reply} I retrieved this information from the {label}."


# Sınav tarihi sorularında da kaynak uyarısı verilmesi için True;
# yalnızca kişi tanıtım/kişisel bilgilerde bırakmak istersen False yap.
CITE_EXAM_DATES = True


def get_source_attribution_reason(user_text: str, rag_hits: list[dict]) -> str | None:
    """Kaynak uyarısının yalnızca kişi/kadro, kişisel bilgi, güncel sınav tarihi veya açık kaynak isteğinde verilmesini sağlar."""
    if not rag_hits:
        return None
    low = _tr_lower(user_text).strip()

    explicit_source_cues = (
        "nereden aldın", "nereden aldin", "kaynağın ne", "kaynagin ne",
        "kaynak nedir", "kaynak ver", "hangi kaynak", "kaynağı ne",
        "where did you get", "what is your source", "cite source",
    )
    if any(k in low for k in explicit_source_cues):
        return "explicit_request"

    person_regex = (
        r"\bkimdir\b|\bkimler\b|\bkim\b|\bkimin\b|\bkime\b|"
        r"bölüm başkan|bolum baskan|anabilim dalı başkan|anabilim dali baskan|"
        r"\bdekan\w*|\brektör\w*|\brektor\w*|enstitü müdür\w*|enstitu mudur\w*|"
        r"danışman\w*|danisman\w*|akademik kadro|öğretim üye\w*|ogretim uye\w*|"
        r"öğretim görevli\w*|ogretim gorevli\w*|araştırma görevli\w*|arastirma gorevli\w*|"
        r"akademisyen\w*|\bhoca\w*|\bprof\.?\b|\bdoç\.?\b|\bdoc\.?\b|"
        r"e-?posta|eposta|\bmail\w*|\btelefon\w*|\bdahili\w*|\bofis\w*|"
        r"\bodası\b|\bodasi\b|\biletişim\w*|\biletisim\w*|özgeçmiş|ozgecmis|"
        r"kişisel bilgi|kisisel bilgi|"
        r"\bwho is\b|\bwho's\b|\bhead of\b|\bdepartment chair\b|\bchairperson\b|"
        r"\bdean\b|\brector\b|\badvisor\b|\bstaff\b|\bfaculty member\b|"
        r"\bprofessor\b|\blecturer\b|\bemail\b|\boffice\b|\bphone\b|\bcontact\b"
    )
    if re.search(person_regex, low):
        return "person_or_staff"

    # Soru doğrudan akademik kadro dosyasına gidiyorsa ve genel ulaşım/bina/lab sorusu değilse kişi bilgisi say
    if (
        rag_hits[0]["source"] == "bilgisayar_akademik_kadro.txt"
        and not re.search(r"ulaşım|ulasim|otobüs|otobus|tramvay|ring|kampüs|kampus|yemekhane|laboratuvar|derslik|\blab\b", low)
    ):
        return "person_or_staff"

    if CITE_EXAM_DATES:
        exam_term_regex = (
            r"sınav\w*|sinav\w*|\bvize\w*|\bfinal\w*|bütünleme\w*|butunleme\w*|"
            r"ara tatil|yarıyıl tatil|yariyil tatil|sömestr|somestr|akademik takvim|"
            r"\bexam\w*|\bmidterm\w*|\bresit\w*|semester break|academic calendar"
        )
        timing_term_regex = (
            r"ne zaman|hangi tarih|tarihi|tarihleri|başlıyor|basliyor|başlayacak|baslayacak|"
            r"başlangıç|baslangic|bitiş|bitis|bitiyor|bitecek|kaçında|kacinda|"
            r"\bwhen\b|what date|\bstart\w*|\bend\w*|schedule"
        )
        if re.search(exam_term_regex, low) and re.search(timing_term_regex, low):
            return "exam_date"

    return None


def pick_primary_source_hit(cite_reason: str, rag_hits: list[dict]) -> dict:
    if not rag_hits:
        return {}
    if cite_reason == "person_or_staff":
        for h in rag_hits:
            if "kadro" in h["source"].lower():
                return h
    elif cite_reason == "exam_date":
        for h in rag_hits:
            src_low = h["source"].lower()
            if "2026_2027" in src_low or "takvim" in src_low:
                return h
    return rag_hits[0]


def _tr_capitalize(text: str) -> str:
    if not text:
        return text
    first = text[0]
    if first == "i":
        return "İ" + text[1:]
    if first == "ı":
        return "I" + text[1:]
    return first.upper() + text[1:]


def strip_unwanted_source_phrase(reply_text: str, lang: str = "tr") -> str:
    """Kaynak istenmeyen sorularda cümle başı/ortası/sonundaki meta kaynak ifadelerini temizler."""
    original = re.sub(r"\s+", " ", reply_text).strip()
    if not original:
        return original

    sentences = re.split(r"(?<=[.!?])\s+", original)
    kept = []

    if lang == "tr":
        meta_source_sentence_re = re.compile(
            r"(?:takvim\w*|kayıt\w*|kaynak\w*|kaynağ\w*|belge\w*|dosya\w*|veri\s*taban\w*|duyuru\w*)"
            r"(?:ndan|nden|ından|inden|dan|den|tan|ten|na|ne|ına|ine)\s+"
            r"(?:(?:bu|o)\s+(?:konuda\s+)?)?(?:bilgi\w*\s+)?"
            r"(?:aldım|alınmıştır|alındı|aktarıyorum|aktarılmaktadır|alınır|baktım|öğrendim|edindim|ulaştım|yararlandım)\.?$"
        )
        leading_clause_re = re.compile(
            r"^(?:(?:akü|afyon\s+kocatepe\s+üniversitesi)\s+)?(?:akademik\s+)?"
            r"(?:takvim\w*|kayıt\w*|kaynağ\w*|kaynak\w*|belge\w*|duyuru\w*)\s+göre[,:\s]+"
        )
    else:
        meta_source_sentence_re = re.compile(
            r"(?:i\s+(?:got|retrieved|took|found)\s+this|this\s+information\s+(?:is|comes)\s+from)"
            r"[^.!?]{0,80}?"
            r"(?:calendar|records|document|source|announcements|directory)\.?$"
        )
        leading_clause_re = re.compile(
            r"^(?:according\s+to|based\s+on)\s+(?:the\s+)?(?:aku\s+)?(?:academic\s+)?"
            r"(?:calendar|records|documents?|source|announcements?|directory)[,:\s]+"
        )

    for s in sentences:
        s_clean = s.strip()
        if not s_clean:
            continue
        s_low = _tr_lower(s_clean) if lang == "tr" else s_clean.lower()
        if meta_source_sentence_re.search(s_low):
            continue
        lead_match = leading_clause_re.match(s_low)
        if lead_match:
            s_clean = s_clean[lead_match.end():].strip()
        if s_clean:
            kept.append(_tr_capitalize(s_clean) if lang == "tr" else (s_clean[0].upper() + s_clean[1:]))

    if kept:
        return " ".join(kept)

    if lang == "tr":
        return "Bu konudaki güncel detaylar şu an elimde bulunmuyor. Güncel bilgi için resmi AKÜ web sitesini veya OBS sistemini kontrol edebilirsin."
    return "I do not have the exact details on that right now. Please check the official AKU website or OBS for up-to-date information."


def get_temporal_context(lang: str = "tr") -> str:
    now = datetime.now()
    if now.month >= 9:
        acad_year = f"{now.year}-{now.year + 1}"
        term_tr, term_en = "Güz Dönemi", "Fall Semester"
    elif now.month == 1:
        acad_year = f"{now.year - 1}-{now.year}"
        term_tr, term_en = "Güz Dönemi (Final/Bütünleme Süreci)", "Fall Semester (Final/Resit Period)"
    else:
        acad_year = f"{now.year - 1}-{now.year}"
        term_tr, term_en = "Bahar Dönemi", "Spring Semester"

    if lang == "tr":
        today_str = f"{now.day} {TR_MONTHS[now.month]} {now.year}"
        return (
            f"GÜNCEL ZAMAN VE AKADEMİK DÖNEM BİLGİSİ:\n"
            f"- Bugünün tarihi: {today_str}\n"
            f"- Aktif Eğitim-Öğretim Yılı ve Dönem: {acad_year} {term_tr}\n"
            f"- TARİH KURALI: Sınav veya akademik takvim sorularında her zaman güncel {acad_year} takvimini kullan. "
            f"Öğrenci özellikle 2025-2026 yılını sormadıkça geçmişte kalmış 2025-2026 tarihlerini (örneğin Ocak 2026) güncel sınav tarihi gibi verme."
        )

    today_str = f"{EN_MONTHS[now.month]} {now.day}, {now.year}"
    return (
        f"CURRENT DATE AND ACADEMIC TERM CONTEXT:\n"
        f"- Today's date: {today_str}\n"
        f"- Active Academic Year & Term: {acad_year} {term_en}\n"
        f"- DATE RULE: Always use the active {acad_year} academic calendar for exam and schedule questions. "
        f"Never present past 2025-2026 dates (such as January 2026) as upcoming exams unless the user explicitly asks about 2025-2026."
    )


async def generate_llm_reply(
    user_text: str,
    tone_instruction: str,
    rag_context: str = "",
    lang: str = "en",
    cite_source_label: str = "",
) -> tuple[str, str | None]:
    sys_prompt = BASE_SYSTEM_PROMPT_TR if lang == "tr" else BASE_SYSTEM_PROMPT
    temporal_ctx = get_temporal_context(lang=lang)
    if cite_source_label:
        if lang == "tr":
            source_directive = (
                f"KAYNAK UYARISI KURALI (ZORUNLU): Bu soru kişi tanıtımı, kişisel/kadro bilgisi veya güncel sınav tarihi içeriyor. "
                f"Yanıtının içinde bilginin '{cite_source_label}' kaynağından alındığını doğal bir dille kısaca belirt."
            )
        else:
            source_directive = (
                f"SOURCE ATTRIBUTION RULE (REQUIRED): This query asks about a person/staff profile or current exam date. "
                f"Briefly state naturally in your reply that this info comes from '{cite_source_label}'."
            )
    else:
        if lang == "tr":
            source_directive = (
                "YANIT TARZI KURALI: Doğrudan ve sade bir dille sorunun cevabını ver. "
                "Metinde sorulan konuya ait yeterli kural veya detay yoksa yalnızca bu bilginin henüz elinde olmadığını söyleyip "
                "resmi AKÜ web sitesini veya OBS sistemini kontrol etmesini öner."
            )
        else:
            source_directive = (
                "RESPONSE STYLE RULE: Answer the question directly and naturally. "
                "If the provided text lacks sufficient rules or details, simply say you do not have that detail yet "
                "and suggest checking the official AKU website or OBS."
            )

    dynamic_system_prompt = (
        f"{sys_prompt}\n\n{temporal_ctx}\n\n{source_directive}\n\nEMOTION GUIDANCE: {tone_instruction}"
    )
    if rag_context:
        dynamic_system_prompt += f"\n\nCAMPUS KNOWLEDGE (Use this verified context):\n{rag_context}"

    messages = [
        {"role": "system", "content": dynamic_system_prompt},
        *chat_history[-10:],
        {"role": "user", "content": user_text},
    ]

    payload = {
        "model": OLLAMA_MODEL,
        "messages": messages,
        "stream": False,
        "format": OLLAMA_RESPONSE_SCHEMA,
        "options": {
            "temperature": 0.35 if rag_context else 0.7,
            "num_predict": 260,
        },
    }

    try:
        async with httpx.AsyncClient(timeout=60.0) as client:
            resp = await client.post(OLLAMA_URL, json=payload)
            if resp.status_code == 400:
                payload["format"] = "json"
                resp = await client.post(OLLAMA_URL, json=payload)
            resp.raise_for_status()
            data = resp.json()

        raw_reply = data.get("message", {}).get("content", "").strip()
        llm_expr, reply = parse_llm_output(raw_reply, lang=lang)

        if not reply:
            fallback = (
                "Üzgünüm, tam anlayamadım. Tekrar söyleyebilir misin?"
                if lang == "tr"
                else "Sorry, I did not catch that. Could you say it again?"
            )
            return fallback, llm_expr

        chat_history.append({"role": "user", "content": user_text})
        chat_history.append({"role": "assistant", "content": reply})
        if len(chat_history) > 20:
            del chat_history[:-20]

        return reply, llm_expr
    except Exception as exc:
        print(f"Ollama bağlantı hatası: {exc}")
        err_msg = (
            "Şu anda yerel dil modelime ulaşamıyorum. Lütfen Ollama'nın çalıştığından emin ol."
            if lang == "tr"
            else "I cannot reach my local language model right now. Please check if Ollama is running."
        )
        return err_msg, None


def fuse_expression(user_text: str, emo_result: dict, llm_expr: str | None, lang: str = "en") -> str:
    bert_emotion = emo_result["emotion"]
    bert_conf = emo_result["confidence"]
    bert_expr = emo_result["expression"]

    if lang == "tr":
        tr_cue = detect_turkish_expression_cue(user_text)
        if tr_cue:
            final_expr = tr_cue
            source = "TR-LexicalCue"
        elif llm_expr == "concerned":
            # Stres/korku/tehlike ipucu yoksa düz sorularda yanlış 'concerned' ifadesini yumuşat
            final_expr = "friendly"
            source = "TR-Guard-Friendly"
        elif llm_expr:
            final_expr = llm_expr
            source = "Llama-Context-TR"
        else:
            final_expr = "friendly"
            source = "TR-Default"
    elif bert_emotion != "neutral" and bert_conf >= 0.55:
        final_expr = bert_expr
        source = "DistilBERT"
    elif llm_expr:
        final_expr = llm_expr
        source = "Llama-Context"
    else:
        final_expr = bert_expr
        source = "DistilBERT-Fallback"

    print(f"[Fusion-{lang}] DistilBERT={bert_emotion}({bert_conf:.2f})->{bert_expr} | LLM={llm_expr} => Final={final_expr} ({source})")
    return final_expr


@app.post("/api/reset")
async def reset_chat():
    chat_history.clear()
    return {"status": "ok"}


@app.post("/api/rag/reload")
async def reload_rag():
    count = rag_engine.build_index()
    return {"status": "ok", "chunks_indexed": count}


async def _synthesize_speech_payload(reply_text: str, lang: str) -> tuple[list[dict], str]:
    voice = "tr-TR-EmelNeural" if lang == "tr" else "en-US-AvaNeural"
    communicate = edge_tts.Communicate(reply_text, voice)

    tmp_file = tempfile.NamedTemporaryFile(suffix=".mp3", delete=False)
    tmp_path = tmp_file.name
    tmp_file.close()

    try:
        await communicate.save(tmp_path)
        frames = viseme_predictor.predict_frames(tmp_path, text=reply_text, lang=lang)
        with open(tmp_path, "rb") as f:
            audio_bytes = f.read()
    finally:
        if os.path.exists(tmp_path):
            os.remove(tmp_path)

    return frames, base64.b64encode(audio_bytes).decode("utf-8")


@app.post("/api/chat")
async def chat_endpoint(request: ChatRequest):
    lang = request.lang if request.lang in {"en", "tr"} else "en"

    # Katman 1: Hızlı kapsam/sağlık/tarif kısıtlama kontrolü
    guardrail = check_scope_guardrail(request.text, lang=lang)
    if guardrail is not None:
        reply_text, final_expression, reason = guardrail
        print(f"[Guardrail-{lang}] Engellendi -> {reason} | İfade={final_expression}")
        frames, audio_base64 = await _synthesize_speech_payload(reply_text, lang=lang)
        return {
            "detected_emotion": reason,
            "confidence": 1.0,
            "expression": final_expression,
            "reply_text": reply_text,
            "guardrail_triggered": True,
            "rag_sources": [],
            "rag_source_details": [],
            "mouth_curve": {"frames": frames},
            "audio_format": "mpeg",
            "audio_base64": audio_base64,
        }

    emo_result = emotion_predictor.predict(request.text)
    rag_hits = rag_engine.retrieve(request.text, top_k=5, min_score=0.25)
    cite_reason = get_source_attribution_reason(request.text, rag_hits)
    should_cite = cite_reason is not None and bool(rag_hits)
    primary_hit = pick_primary_source_hit(cite_reason, rag_hits) if should_cite else {}
    cite_label = ""
    if primary_hit:
        cite_label = (
            (primary_hit.get("source_label_tr") if lang == "tr" else primary_hit.get("source_label_en"))
            or primary_hit.get("source", "")
        )

    rag_context = rag_engine.format_context(rag_hits, lang=lang)
    if not should_cite and rag_context:
        rag_context = re.sub(r"^\[Kaynak:.*?\]\n?", "", rag_context, flags=re.MULTILINE)

    reply_text, llm_expr = await generate_llm_reply(
        request.text,
        emo_result["tone_instruction"],
        rag_context=rag_context,
        lang=lang,
        cite_source_label=cite_label,
    )

    final_expression = fuse_expression(request.text, emo_result, llm_expr, lang=lang)

    # Katman 2: Yalnızca kişi/kadro, kişisel bilgi, güncel sınav tarihi veya açık kaynak isteğinde uyarı ver
    is_refusal = is_refusal_or_missing_reply(reply_text, lang=lang)
    if not is_refusal and should_cite and primary_hit:
        reply_text = ensure_source_attribution(reply_text, [primary_hit], lang=lang)
        rag_source_details = build_source_details([primary_hit], lang=lang)
        rag_sources = [d["source"] for d in rag_source_details]
    else:
        if not should_cite:
            reply_text = strip_unwanted_source_phrase(reply_text, lang=lang)
        rag_source_details = []
        rag_sources = []

    print(f"[Citation-{lang}] should_cite={should_cite} | reason={cite_reason} | sources={rag_sources}")

    frames, audio_base64 = await _synthesize_speech_payload(reply_text, lang=lang)

    return {
        "detected_emotion": emo_result["emotion"],
        "confidence": emo_result["confidence"],
        "expression": final_expression,
        "reply_text": reply_text,
        "guardrail_triggered": is_refusal,
        "rag_sources": rag_sources,
        "rag_source_details": rag_source_details,
        "mouth_curve": {"frames": frames},
        "audio_format": "mpeg",
        "audio_base64": audio_base64,
    }


HALLUCINATION_PHRASES = {
    "altyazı m.k.",
    "altyazı m.k",
    "izlediğiniz için teşekkürler",
    "izlediğiniz için teşekkür ederim",
    "abone olmayı unutmayın",
    "thank you for watching",
    "thanks for watching",
    "subtitles by",
}


def _transcribe_audio_file(audio_path: str, lang: str = "en") -> str:
    target_lang = lang if lang in {"en", "tr"} else "en"
    prompt = (
        "Afyon Kocatepe Üniversitesi, AKÜ, ANS Kampüsü, Bilgisayar Mühendisliği bölümü, OBS, Erasmus, TÜBİTAK, vize ve final sınavları."
        if target_lang == "tr"
        else "Afyon Kocatepe University, AKU, ANS Campus, Computer Engineering Department, OBS, Erasmus, TUBITAK, midterm and final exams."
    )
    segments, _ = stt_model.transcribe(
        audio_path,
        language=target_lang,
        beam_size=5,
        best_of=5,
        temperature=0.0,
        condition_on_previous_text=False,
        no_speech_threshold=0.6,
        compression_ratio_threshold=2.2,
        vad_filter=True,
        vad_parameters={
            "min_silence_duration_ms": 550,
            "speech_pad_ms": 250,
        },
        initial_prompt=prompt,
    )
    text = " ".join(seg.text.strip() for seg in segments if seg.text.strip()).strip()
    cleaned_check = text.lower().strip(".,!? ")
    if len(cleaned_check) < 2 or cleaned_check in HALLUCINATION_PHRASES:
        return ""
    return text


@app.post("/api/stt")
async def speech_to_text_endpoint(audio: UploadFile = File(...), lang: str = Form("en")):
    audio_bytes = await audio.read()
    if not audio_bytes:
        raise HTTPException(status_code=400, detail="Empty audio recording.")

    suffix = os.path.splitext(audio.filename or "recording.wav")[1] or ".wav"
    tmp_file = tempfile.NamedTemporaryFile(suffix=suffix, delete=False)
    tmp_path = tmp_file.name
    tmp_file.close()

    try:
        with open(tmp_path, "wb") as f:
            f.write(audio_bytes)
        transcript = await run_in_threadpool(_transcribe_audio_file, tmp_path, lang)
    finally:
        if os.path.exists(tmp_path):
            os.remove(tmp_path)

    print(f"[STT-{lang.upper()}] Transcript: {transcript}")
    return {"status": "ok", "text": transcript}


@app.get("/")
async def root():
    return FileResponse("src/avatar/index.html")


app.mount("/", StaticFiles(directory="src/avatar"), name="static")
