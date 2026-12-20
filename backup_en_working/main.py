import os
import re
import json
import base64
import tempfile
import httpx
from fastapi import FastAPI, UploadFile, File, HTTPException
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
    "You are a warm, helpful 3D personal campus assistant for Afyon Kocatepe University (AKU) "
    "located at Ahmet Necdet Sezer (ANS) Campus in Afyonkarahisar, Turkey, speaking out loud to a student. "
    "Return a JSON object with exactly two fields: 'expression' and 'reply'. "
    "Set 'expression' to one of: happy, sad, concerned, curious, friendly. "
    "Use 'concerned' whenever the user mentions danger, injury, fear, anger, stress, exam anxiety, or an accident. "
    "In 'reply', write ONLY your spoken response in natural English (1 to 3 short sentences maximum). "
    "Never put any tags, labels, markdown, bullet points, asterisks, stage directions, or emojis inside 'reply'. "
    "RAG GROUNDING RULE: When CAMPUS KNOWLEDGE is provided, answer ALL parts of the student's university question "
    "(faculty locations, transportation, department chairs, course schedules, exam rules, exam dates) strictly from that knowledge "
    "and translate any Turkish facts into natural spoken English. "
    "ANNOUNCEMENT & COURSE TRANSLATION RULE: Always translate Turkish announcement titles, course names, and event titles into natural English (for example, 'Sayısal Mantık Tasarımı Mazeret Sınavı' as 'Digital Logic Design Make-up Exam', 'Öğrenim Hareketliliği Başvuru İlanı' as 'Study Mobility Application Announcement'). Keep only proper acronyms like AKU, OBS, TRT, COP31, TUBITAK, or Erasmus+ as-is, and NEVER leave untranslated Turkish phrases in your reply. "
    "TITLE TRANSLATION RULE: Always translate Turkish academic titles into natural English: "
    "'Prof. Dr.' as 'Professor', 'Doç. Dr.' as 'Associate Professor', "
    "'Dr. Öğr. Üyesi' or 'Dr. Öğretim Üyesi' as 'Assistant Professor', "
    "'Arş. Gör.' as 'Research Assistant', and 'Öğr. Gör.' as 'Lecturer'. "
    "NEVER output untranslated Turkish titles like 'Ogretim Uyesi', 'Ogr. Uyesi', 'Doc. Dr.', or 'Ars. Gor.' in English. "
    "If a specific AKU fact is missing or has a placeholder tag in the knowledge, simply say naturally that you do not have the updated information yet "
    "and suggest checking the official Afyon Kocatepe University website or OBS. "
    "NEVER mention words like 'GUNCELLE', 'placeholder', 'knowledge database', or 'context' out loud, and NEVER invent names or dates."
)

# Modeller sunucu başlarken bir kez belleğe yüklenir
viseme_predictor = VisemePredictor("models/wav2vec2_viseme_model.pt")
emotion_predictor = EmotionPredictor("models/emotion_distilbert")
rag_engine = CampusRAGEngine("knowledge_base")
print("[STT] Yerel faster-whisper modeli yükleniyor (base, int8)...")
stt_model = WhisperModel("base", device="cpu", compute_type="int8")
print("[STT] Yerel faster-whisper modeli hazır.")

# Kısa süreli sohbet hafızası
chat_history: list[dict[str, str]] = []


class ChatRequest(BaseModel):
    text: str
    avatar: str = "female"


def clean_for_tts(text: str) -> str:
    """TTS, ekran metni ve dudak modelini bozabilecek etiket, Markdown ve emojileri temizler."""
    text = re.sub(
        r"[\[<(*_`]*\bexpr(?:ession)?\s*[:=]\s*[a-zA-Z_-]+[\]\)>*_`]*",
        "",
        text,
        flags=re.IGNORECASE,
    )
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


def parse_llm_output(raw_text: str) -> tuple[str | None, str]:
    """JSON yanıtından ifade ve temiz konuşma metnini ayırır; JSON bozulursa güvenli yedek uygular."""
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

    return llm_expr, clean_for_tts(reply_text)


async def generate_llm_reply(
    user_text: str,
    tone_instruction: str,
    rag_context: str = "",
) -> tuple[str, str | None]:
    dynamic_system_prompt = f"{BASE_SYSTEM_PROMPT}\n\nEMOTION GUIDANCE: {tone_instruction}"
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
            "num_predict": 220,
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
        llm_expr, reply = parse_llm_output(raw_reply)

        if not reply:
            return "Sorry, I did not catch that. Could you say it again?", llm_expr

        chat_history.append({"role": "user", "content": user_text})
        chat_history.append({"role": "assistant", "content": reply})
        if len(chat_history) > 20:
            del chat_history[:-20]

        return reply, llm_expr
    except Exception as exc:
        print(f"Ollama bağlantı hatası: {exc}")
        return "I cannot reach my local language model right now. Please check if Ollama is running.", None


def fuse_expression(emo_result: dict, llm_expr: str | None) -> str:
    bert_emotion = emo_result["emotion"]
    bert_conf = emo_result["confidence"]
    bert_expr = emo_result["expression"]

    if bert_emotion != "neutral" and bert_conf >= 0.55:
        final_expr = bert_expr
        source = "DistilBERT"
    elif llm_expr:
        final_expr = llm_expr
        source = "Llama-Context"
    else:
        final_expr = bert_expr
        source = "DistilBERT-Fallback"

    print(f"[Fusion] DistilBERT={bert_emotion}({bert_conf:.2f})->{bert_expr} | LLM={llm_expr} => Final={final_expr} ({source})")
    return final_expr


@app.post("/api/reset")
async def reset_chat():
    chat_history.clear()
    return {"status": "ok"}


@app.post("/api/rag/reload")
async def reload_rag():
    count = rag_engine.build_index()
    return {"status": "ok", "chunks_indexed": count}


@app.post("/api/chat")
async def chat_endpoint(request: ChatRequest):
    emo_result = emotion_predictor.predict(request.text)
    rag_hits = rag_engine.retrieve(request.text, top_k=5, min_score=0.25)
    rag_context = rag_engine.format_context(rag_hits)

    reply_text, llm_expr = await generate_llm_reply(
        request.text,
        emo_result["tone_instruction"],
        rag_context=rag_context,
    )

    final_expression = fuse_expression(emo_result, llm_expr)

    voice = "en-US-GuyNeural" if request.avatar == "male" else "en-US-AvaNeural"
    communicate = edge_tts.Communicate(reply_text, voice)

    tmp_file = tempfile.NamedTemporaryFile(suffix=".mp3", delete=False)
    tmp_path = tmp_file.name
    tmp_file.close()

    try:
        await communicate.save(tmp_path)
        frames = viseme_predictor.predict_frames(tmp_path)

        with open(tmp_path, "rb") as f:
            audio_bytes = f.read()
    finally:
        if os.path.exists(tmp_path):
            os.remove(tmp_path)

    audio_base64 = base64.b64encode(audio_bytes).decode("utf-8")

    return {
        "detected_emotion": emo_result["emotion"],
        "confidence": emo_result["confidence"],
        "expression": final_expression,
        "reply_text": reply_text,
        "rag_sources": [h["source"] for h in rag_hits],
        "mouth_curve": {"frames": frames},
        "audio_format": "mpeg",
        "audio_base64": audio_base64,
    }


def _transcribe_audio_file(audio_path: str) -> str:
    segments, _ = stt_model.transcribe(
        audio_path,
        language="en",
        beam_size=1,
        vad_filter=True,
        initial_prompt="Afyon Kocatepe University, AKU, ANS Campus, Computer Engineering, OBS, Erasmus, TUBITAK, midterm, final exam.",
    )
    return " ".join(seg.text.strip() for seg in segments if seg.text.strip()).strip()


@app.post("/api/stt")
async def speech_to_text_endpoint(audio: UploadFile = File(...)):
    audio_bytes = await audio.read()
    if not audio_bytes:
        raise HTTPException(status_code=400, detail="Empty audio recording.")

    suffix = os.path.splitext(audio.filename or "recording.webm")[1] or ".webm"
    tmp_file = tempfile.NamedTemporaryFile(suffix=suffix, delete=False)
    tmp_path = tmp_file.name
    tmp_file.close()

    try:
        with open(tmp_path, "wb") as f:
            f.write(audio_bytes)
        transcript = await run_in_threadpool(_transcribe_audio_file, tmp_path)
    finally:
        if os.path.exists(tmp_path):
            os.remove(tmp_path)

    print(f"[STT-EN] Transcript: {transcript}")
    return {"status": "ok", "text": transcript}


@app.get("/")
async def root():
    return FileResponse("src/avatar/index.html")


app.mount("/", StaticFiles(directory="src/avatar"), name="static")
