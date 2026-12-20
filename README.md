# Etkileşimli 3D Avatar Chatbot (AKÜ Asistan Varyantı)

Orijinal 3D avatar chatbot projesinin; özel asistan VRM modeli (`asistan_test.vrm`), ofis arka planı, kurum logosu ve optimize edilmiş duruş/mimik ayarlarıyla yapılandırılmış bağımsız sürümüdür.

## Özellikler
- **Özel Asistan Arayüzü:** Varsayılan olarak `asistan_test.vrm` modeli, ofis arka planı, AKÜ logosu ve kalibre edilmiş dudak/mimik parametreleri ile açılır.
- **Duygu Analizi & Lip-Sync:** DistilBERT duygu analizi ve Wav2Vec2 tabanlı gerçek zamanlı dudak senkronizasyonu.
- **Yerel LLM & RAG Bilgi Tabanı:** Ollama (`llama3.1:8b`) ve kurumsal AKÜ dokümanlarıyla kaynaklı yanıt üretimi.

## Kurulum ve Çalıştırma
1. Gerekli Python kütüphanelerini yükleyin:
```bash
pip install -r requirements.txt
```
2. **Yerel Dil Modelini (Ollama) Hazırlayın:**
```bash
ollama pull llama3.1:8b
```
3. **Model Ağırlıklarını İndirin:** Büyük model ağırlıklarını [Releases (v1.0)](https://github.com/dilaracb/avatar-chatbot-asistan/releases/tag/v1.0) bölümünden indirip yerleştirin:
   - `wav2vec2_viseme_model.pt` -> `models/`
   - `model.safetensors` -> `models/emotion_distilbert/`
4. Sunucuyu başlatın:
```bash
uvicorn main:app --reload --port 8001
```
5. Tarayıcıda `http://127.0.0.1:8001` adresini açın.
