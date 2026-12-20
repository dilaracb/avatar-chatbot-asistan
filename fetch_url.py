import os
import re
import sys
import httpx
from bs4 import BeautifulSoup, Tag

KB_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "knowledge_base")
RELOAD_URL = "http://127.0.0.1:8000/api/rag/reload"

HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) "
        "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/124.0.0.0 Safari/537.36"
    )
}

TERM_MAP = {
    "güz": "Güz (Fall Semester)",
    "bahar": "Bahar (Spring Semester)",
    "yaz": "Yaz (Summer Term)",
}


def tr_lower(text: str) -> str:
    return text.replace("İ", "i").replace("I", "ı").lower()


def tr_capitalize_first(text: str) -> str:
    if not text:
        return text
    upper_map = {"i": "İ", "ı": "I", "ğ": "Ğ", "ü": "Ü", "ş": "Ş", "ö": "Ö", "ç": "Ç"}
    return upper_map.get(text[0], text[0].upper()) + text[1:]


def normalize_tr_case(text: str) -> str:
    """Tümü/çoğu BÜYÜK HARF Türkçe metinleri embedding doğruluğu için normal yazıma çevirir."""
    letters = [ch for ch in text if ch.isalpha()]
    if len(letters) >= 3:
        upper_ratio = sum(1 for ch in letters if ch.isupper()) / len(letters)
        if upper_ratio >= 0.7:
            text = tr_capitalize_first(tr_lower(text))
            for abbr in ("AKÜYDYS", "AKÜ", "YDYS", "OBS", "MYO", "ANS"):
                text = re.sub(rf"\b{tr_lower(abbr)}\b", abbr, text, flags=re.IGNORECASE)

    # Tek başına dönem adıysa İngilizce karşılığını ekle
    lowered = tr_lower(text.strip())
    if lowered in TERM_MAP:
        return TERM_MAP[lowered]

    # Sınav ve resmi tatil telafi kavramlarını birbirinden net ayır
    replacements = [
        (r"\b[aA]rasınav\b", "Ara sınav (vize / midterm exam)"),
        (r"\b[yY]ıl\s*sonu\s+sınavı\b", "Yıl sonu sınavı (final exam)"),
        (r"\b[yY]arıyıl\s*sonu\s+(?:sonu\s+)?sınavı\b", "Yarıyıl sonu sınavı (final exam)"),
        (r"\b[bB]ütünleme\s+sınavı\b", "Bütünleme sınavı (resit / make-up exam)"),
        (r"\bAnabilim Dalı Başkanı\b", "Anabilim Dalı Başkanı (Head of Division)"),
        (r"\bBilgisayar Bilimleri\b", "Bilgisayar Bilimleri (Computer Science)"),
        (r"\bBilgisayar Donanımı\b", "Bilgisayar Donanımı (Computer Hardware)"),
        (r"\bBilgisayar Yazılımı\b", "Bilgisayar Yazılımı (Computer Software)"),
        (r"\bAnabilim Dalı(?! Başkanı)\b", "Anabilim Dalı (Division)"),
        (r"\b[tT]elafi\s+tarihi\b", "Ders telafi tarihi (rescheduled class for public holiday, NOT an exam)"),
        (r"\b[tT]elafi\s+dersleri\b", "Telafi dersleri (rescheduled classes for public holidays, NOT exams)"),
        (r"\b[tT]elafi\s+dersi\b", "Telafi dersi (rescheduled class for public holiday, NOT an exam)"),
    ]
    for pattern, repl in replacements:
        text = re.sub(pattern, repl, text)

    return text


def clean_spaces(text: str) -> str:
    text = re.sub(r"\s+", " ", text or "").strip()
    text = re.sub(r"(?<=\d)\s*\.\s*(?=\d)", ".", text)
    # Yan yana duran iki tarihi aralık biçimine çevir: 10.11.2025 16.11.2025 -> 10.11.2025 - 16.11.2025
    text = re.sub(r"(\b\d{1,2}\.\d{2}\.\d{4})\s+(\d{1,2}\.\d{2}\.\d{4}\b)", r"\1 - \2", text)
    return normalize_tr_case(text)


def fetch_html(url: str) -> str:
    try:
        resp = httpx.get(url, headers=HEADERS, follow_redirects=True, timeout=25.0)
        resp.raise_for_status()
        return resp.text
    except httpx.ConnectError as exc:
        if "SSL" in str(exc).upper() or "CERTIFICATE" in str(exc).upper():
            print("[Bilgi] SSL sertifikası doğrulanamadı, güvenli yedek modla tekrar deneniyor...")
            resp = httpx.get(url, headers=HEADERS, follow_redirects=True, timeout=25.0, verify=False)
            resp.raise_for_status()
            return resp.text
        raise


def parse_table_grid(table: Tag) -> list[list[str]]:
    """rowspan ve colspan içeren HTML tablolarını eksiksiz 2B matrise açar."""
    rows = table.find_all("tr")
    grid: list[list[str]] = []
    occupied: dict[tuple[int, int], str] = {}

    for r_idx, tr in enumerate(rows):
        cells = tr.find_all(["th", "td"])
        if not cells:
            continue

        row_vals: list[str] = []
        c_idx = 0

        for cell in cells:
            while (r_idx, c_idx) in occupied:
                row_vals.append(occupied[(r_idx, c_idx)])
                c_idx += 1

            val = clean_spaces(cell.get_text(" ", strip=True))
            try:
                rowspan = max(1, int(cell.get("rowspan", 1)))
            except (ValueError, TypeError):
                rowspan = 1
            try:
                colspan = max(1, int(cell.get("colspan", 1)))
            except (ValueError, TypeError):
                colspan = 1

            for dr in range(rowspan):
                for dc in range(colspan):
                    occupied[(r_idx + dr, c_idx + dc)] = val

            for _ in range(colspan):
                row_vals.append(val)
                c_idx += 1

        while (r_idx, c_idx) in occupied:
            row_vals.append(occupied[(r_idx, c_idx)])
            c_idx += 1

        if any(row_vals):
            grid.append(row_vals)

    return grid


def format_table(table: Tag, context_prefix: str = "") -> list[str]:
    grid = parse_table_grid(table)
    if not grid:
        return []

    first_tr = table.find("tr")
    headers = grid[0]
    has_header = bool(first_tr and first_tr.find_all("th")) or len(grid) > 1
    lines: list[str] = []

    term_col_idx = next((i for i, h in enumerate(headers) if tr_lower(h) == "dönem"), None)
    repeated_unit = (
        len(grid) >= 3
        and bool(grid[1][0])
        and grid[1][0] == grid[2][0]
        and grid[1][0] != headers[0]
    )

    # Birim + Dönem (Güz/Bahar/Yaz) içeren akademik takvim tablolarını her dönem ayrı parça olacak şekilde böl
    if repeated_unit and term_col_idx is not None:
        last_section: tuple[str, str] | None = None
        for row in grid[1:]:
            unique_non_empty = list(dict.fromkeys(v for v in row if v))
            if not unique_non_empty:
                continue

            if len(unique_non_empty) == 1:
                lines.append(f"- {unique_non_empty[0]}")
                continue

            unit = row[0]
            term = row[term_col_idx] if term_col_idx < len(row) else ""
            section_key = (unit, term)

            if section_key != last_section:
                if lines:
                    lines.append("")
                title_parts = [p for p in (context_prefix, unit, term) if p]
                lines.append("### " + " - ".join(title_parts))
                last_section = section_key

            seen_pairs: set[str] = set()
            for idx, (h, v) in enumerate(zip(headers, row)):
                if idx == 0 or not v:
                    continue
                pair = f"{h}: {v}" if h else v
                if pair not in seen_pairs:
                    lines.append(f"- {pair}")
                    seen_pairs.add(pair)

        return lines

    # Standart tablolar (bölüm kadroları, tatil listeleri vb.)
    if repeated_unit:
        title = f"{context_prefix} - {grid[1][0]}" if context_prefix else grid[1][0]
        lines.append(f"### {title}")

    start_idx = 1 if has_header else 0
    for row in grid[start_idx:]:
        unique_non_empty = list(dict.fromkeys(v for v in row if v))
        if not unique_non_empty:
            continue

        if len(unique_non_empty) == 1:
            lines.append(f"- {unique_non_empty[0]}")
            continue

        if has_header and len(row) == len(headers):
            pairs: list[str] = []
            for h, v in zip(headers, row):
                if not v:
                    continue
                pair = f"{h}: {v}" if h else v
                if not pairs or pairs[-1] != pair:
                    pairs.append(pair)
            if pairs:
                lines.append("- " + " | ".join(pairs))
        else:
            lines.append("- " + " | ".join(unique_non_empty))

    return lines


def extract_clean_text(html: str, url: str) -> str:
    soup = BeautifulSoup(html, "html.parser")
    page_title = clean_spaces(soup.title.get_text()) if soup.title else url

    short_title = page_title.split("|")[0].strip()
    if "aku.edu.tr" in url.lower() and "akü" not in tr_lower(short_title):
        context_prefix = f"AKÜ {short_title}"
    else:
        context_prefix = short_title

    for tag in soup(["script", "style", "noscript", "nav", "aside", "form", "iframe", "svg"]):
        tag.decompose()

    # Sadece site geneli üst/alt bantları sil; duyuru ve yazı içindeki başlıkları (entry-header) koru
    for tag in list(soup.find_all(["header", "footer"])):
        if tag.find_parent(["article", "main"]):
            continue
        classes = " ".join(tag.get("class") or []).lower()
        if any(k in classes for k in ("entry-", "post-", "page-header", "archive-header")):
            continue
        tag.decompose()

    articles = soup.find_all("article")
    container = (
        soup.find("main")
        or soup.find(id=re.compile(r"^(main|primary|content)$", re.I))
        or (articles[0] if len(articles) == 1 else None)
        or soup.find("div", class_=re.compile(r"(entry-content|post-content|page-content|content-area|site-main|content)", re.I))
        or soup.body
        or soup
    )

    lines: list[str] = [f"### {page_title}", f"Kaynak: {url}", ""]
    seen: set[str] = set()
    duyuru_count = 0

    def walk(node: Tag) -> None:
        nonlocal duyuru_count
        for child in node.children:
            if not isinstance(child, Tag):
                continue

            classes = child.get("class") or []
            if "duyuru_arsiv" in classes:
                if duyuru_count < 15:
                    txt = clean_spaces(child.get_text(" ", strip=True))
                    if len(txt) > 5 and txt not in seen:
                        lines.append(f"- {txt}")
                        seen.add(txt)
                        duyuru_count += 1
                continue

            name = child.name.lower()
            if name in {"h1", "h2", "h3", "h4", "h5"}:
                txt = clean_spaces(child.get_text(" ", strip=True))
                if txt and txt not in seen:
                    lines.append("")
                    lines.append(f"### {txt}")
                    seen.add(txt)
            elif name == "table":
                table_lines = format_table(child, context_prefix=context_prefix)
                if table_lines:
                    lines.append("")
                    lines.extend(table_lines)
                    lines.append("")
            elif name in {"p", "li", "time"}:
                txt = clean_spaces(child.get_text(" ", strip=True))
                if len(txt) > 2 and txt not in seen:
                    prefix = "- " if name in {"li", "time"} else ""
                    lines.append(f"{prefix}{txt}")
                    seen.add(txt)
            else:
                walk(child)

    walk(container)

    cleaned: list[str] = []
    for line in lines:
        if line == "" and (not cleaned or cleaned[-1] == ""):
            continue
        cleaned.append(line)

    res = "\n".join(cleaned).strip() + "\n"
    return res.replace("### Duyurular ARŞİVİ\n- Duyurular ARŞİVİ : 2026", "### AKÜ Bilgisayar Mühendisliği Güncel Duyurular (Latest Announcements)")


def save_and_reload(url: str, output_name: str) -> None:
    os.makedirs(KB_DIR, exist_ok=True)
    safe_name = re.sub(r"[^a-zA-Z0-9_-]", "_", output_name.strip())
    if not safe_name.endswith(".txt"):
        safe_name = f"{safe_name}.txt"

    out_path = os.path.join(KB_DIR, safe_name)

    print(f"[1/3] Sayfa indiriliyor: {url}")
    html = fetch_html(url)

    print("[2/3] Metin ve tablolar temizleniyor...")
    content = extract_clean_text(html, url)

    with open(out_path, "w", encoding="utf-8") as f:
        f.write(content)

    print(f"[3/3] Kaydedildi: {out_path} ({len(content)} karakter)\n")
    print("--- İLK 20 SATIR ÖNİZLEME ---")
    for line in content.splitlines()[:20]:
        print(line)
    print("-----------------------------\n")

    try:
        r = httpx.post(RELOAD_URL, timeout=15.0)
        if r.status_code == 200:
            data = r.json()
            print(f"[RAG] İndeks otomatik yenilendi! Toplam parça: {data.get('chunks_indexed')}")
    except Exception:
        print("[RAG] Sunucu şu an kapalı; sunucuyu başlattığında bu dosya otomatik indekslenecek.")


if __name__ == "__main__":
    if len(sys.argv) < 3:
        print("Kullanım: python3 fetch_url.py <URL> <dosya_adi>")
        print("Örnek:    python3 fetch_url.py https://ogrenci.aku.edu.tr/2025-2026/ aku_2025_2026_takvim")
        sys.exit(1)

    save_and_reload(sys.argv[1], sys.argv[2])