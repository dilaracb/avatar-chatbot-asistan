import json
import os
import re
import sys
import httpx

from fetch_url import KB_DIR, RELOAD_URL, extract_clean_text, fetch_html

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
SOURCES_FILE = os.path.join(BASE_DIR, "aku_sources.json")


def sanitize_filename(name: str) -> str:
    safe = re.sub(r"[^a-zA-Z0-9_-]", "_", name.strip())
    if not safe.endswith(".txt"):
        safe = f"{safe}.txt"
    return safe


def sync_all() -> None:
    if not os.path.exists(SOURCES_FILE):
        print(f"[Hata] Kaynak listesi bulunamadı: {SOURCES_FILE}")
        sys.exit(1)

    with open(SOURCES_FILE, "r", encoding="utf-8") as f:
        sources = json.load(f)

    os.makedirs(KB_DIR, exist_ok=True)

    active_sources = [s for s in sources if s.get("enabled", True)]
    if not active_sources:
        print("[Bilgi] aku_sources.json içinde aktif (enabled: true) bağlantı yok.")
        return

    print(f"Toplam {len(active_sources)} aktif AKÜ kaynağı güncelleniyor...\n")

    success_count = 0
    failed: list[tuple[str, str]] = []

    for idx, item in enumerate(active_sources, start=1):
        name = str(item.get("name", "")).strip()
        url = str(item.get("url", "")).strip()

        if not name or not url.startswith(("http://", "https://")):
            print(f"[{idx}/{len(active_sources)}] ATLANDI (geçersiz ad veya URL): {name or url}")
            continue

        out_path = os.path.join(KB_DIR, sanitize_filename(name))
        print(f"[{idx}/{len(active_sources)}] İndiriliyor: {name} -> {url}")

        try:
            html = fetch_html(url)
            content = extract_clean_text(html, url)

            with open(out_path, "w", encoding="utf-8") as f:
                f.write(content)

            line_count = len(content.splitlines())
            print(f"    -> Kaydedildi: {os.path.basename(out_path)} ({len(content)} karakter, {line_count} satır)")
            success_count += 1
        except Exception as exc:
            print(f"    -> [HATA] Çekilemedi: {exc}")
            failed.append((name, str(exc)))

    print("\n--- ÖZET ---")
    print(f"Başarılı: {success_count} | Hatalı: {len(failed)}")
    if failed:
        for name, err in failed:
            print(f"  - {name}: {err}")

    if success_count > 0:
        try:
            resp = httpx.post(RELOAD_URL, timeout=20.0)
            if resp.status_code == 200:
                data = resp.json()
                print(f"\n[RAG] İndeks tek seferde yenilendi! Toplam parça: {data.get('chunks_indexed')}")
        except Exception:
            print("\n[RAG] Sunucu şu an kapalı; başlattığında tüm yeni dosyalar otomatik indekslenecek.")


if __name__ == "__main__":
    sync_all()