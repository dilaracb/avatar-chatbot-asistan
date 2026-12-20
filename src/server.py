from pathlib import Path
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from src.common.contracts import ResponsePackage
from src.pipeline import process_user_text_pipeline

app = FastAPI(title="Avatar Chatbot API", version="0.1.0")

# Tarayıcı ve yerel istekler için CORS izinleri
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


class ChatRequest(BaseModel):
    text: str


@app.post("/api/chat", response_model=ResponsePackage)
async def chat_endpoint(request: ChatRequest):
    """
    Kullanıcıdan gelen metni alır, duygu ve dudak boru hattını çalıştırır,
    avatar için ResponsePackage sözleşmesini döner.
    """
    cleaned_text = request.text.strip()
    if not cleaned_text:
        raise HTTPException(status_code=400, detail="Mesaj boş olamaz.")
    return process_user_text_pipeline(cleaned_text)


# Avatar web arayüzü dosyalarını (HTML/JS/VRM) sunacak statik dizin
avatar_dir = Path(__file__).resolve().parent / "avatar"
if avatar_dir.exists():
    app.mount("/", StaticFiles(directory=str(avatar_dir), html=True), name="avatar")
