"""Mid Scan Backend Server (Python 3 stdlib + sqlite3)."""

from __future__ import annotations

import json
import math
import mimetypes
import os
import re
import secrets
import sqlite3
import traceback
import urllib.error
import urllib.parse
import urllib.request
from datetime import datetime
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
USERS_FILE = DATA_DIR / "users.json"
MEDICINES_FILE = BASE_DIR / "medicines.json"
SQLITE_DB_FILE = BASE_DIR / "eg_drugs.sqlite"
ENV_FILE = BASE_DIR / ".env"

PUBLIC_FILES = {"index.html", "medicines.json", "logo.png", "new_logo.png", "image_62b8922b.jpg", "logo.jpg", "dr-fahman-avatar.svg"}

_GEMINI_WORKING_ROUTE: tuple[str, str] | None = None

FORM_STOP_WORDS = {
    "tab", "tabs", "tablet", "tablets", "cap", "caps", "capsule", "capsules",
    "syrup", "susp", "suspension", "vial", "amp", "ampoule", "cream", "gel",
    "oint", "ointment", "drops", "drop", "spray", "supp", "suppository",
    "sachet", "sachets", "powder", "pd", "oral", "solution", "sol", "f", "c",
    "sr", "xr", "er", "mr", "cr", "iv", "im", "for", "inj", "inf", "eye",
    "ear", "nasal", "skin", "lotion", "shampoo", "film", "coated", "effervescent",
}


def load_env(path: Path) -> dict[str, str]:
    """Load key=value pairs from .env without overriding existing process env."""
    env: dict[str, str] = {}
    if not path.exists():
        return env
    for raw_line in path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, val = line.split("=", 1)
        key = key.strip()
        val = val.strip().strip('"').strip("'")
        if key:
            env[key] = val
            os.environ.setdefault(key, val)
    return env


load_env(ENV_FILE)


def get_gemini_key() -> str:
    key = os.environ.get("GEMINI_API_KEY", "").strip()
    if not key or key == "your_gemini_api_key_here":
        return ""
    return key


def get_gemini_model() -> str:
    return os.environ.get("GEMINI_MODEL", "gemini-3.1-flash-lite-preview").strip() or "gemini-3.1-flash-lite-preview"


def get_gemini_provider(api_key: str | None = None) -> str:
    """Detect whether the key uses Vertex AI Express (AQ.*) or Google AI Studio (AIza*)."""
    forced = os.environ.get("GEMINI_PROVIDER", "").strip().lower()
    if forced in ("vertex", "vertex_express", "express"):
        return "vertex_express"
    if forced in ("aistudio", "ai_studio", "studio"):
        return "ai_studio"
    key = (api_key if api_key is not None else get_gemini_key()).strip()
    if key.startswith("AQ."):
        return "vertex_express"
    return "ai_studio"


def build_gemini_url(api_key: str, model: str, provider: str | None = None) -> str:
    """Build the generateContent REST URL for Vertex AI Express or Google AI Studio."""
    encoded_model = urllib.parse.quote(model)
    resolved = provider or get_gemini_provider(api_key)
    if resolved == "vertex_express":
        return (
            f"https://aiplatform.googleapis.com/v1/publishers/google/models/"
            f"{encoded_model}:generateContent"
        )
    return (
        f"https://generativelanguage.googleapis.com/v1beta/models/"
        f"{encoded_model}:generateContent"
    )


def _gemini_provider_and_model_lists(api_key: str, model: str) -> tuple[list[str], list[str]]:
    """Return ordered providers and models to try for the given API key."""
    forced = os.environ.get("GEMINI_PROVIDER", "").strip().lower()
    if forced in ("vertex", "vertex_express", "express"):
        providers = ["vertex_express"]
    elif forced in ("aistudio", "ai_studio", "studio"):
        providers = ["ai_studio"]
    elif api_key.startswith("AQ."):
        providers = ["vertex_express", "ai_studio"]
    else:
        providers = ["ai_studio", "vertex_express"]

    models: list[str] = []
    for m in (model, "gemini-3.1-flash-lite-preview", "gemini-flash-lite-latest", "gemini-3-flash-preview"):
        if m and m not in models:
            models.append(m)
    return providers, models


def normalize_text(text: str) -> str:
    """Normalize Arabic and Latin text for flexible medicine search."""
    if not text:
        return ""
    s = text.lower().strip()
    replacements = {
        "أ": "ا",
        "إ": "ا",
        "آ": "ا",
        "ى": "ي",
        "ة": "ه",
        "ؤ": "و",
        "ئ": "ي",
    }
    for src, dst in replacements.items():
        s = s.replace(src, dst)
    s = re.sub(r"[\u064B-\u065F\u0670]", "", s)
    s = re.sub(r"[^\w\s\u0600-\u06FF]", " ", s)
    return re.sub(r"\s+", " ", s).strip()


def _clean_str(value: Any, default: str = "") -> str:
    if value is None or isinstance(value, (list, dict)):
        return default
    txt = str(value).strip()
    return txt or default


def log_server_error(context: str, err: Any) -> None:
    """Append error details to data/server.log and print to console."""
    msg = f"[{datetime.now().isoformat(timespec='seconds')}] [{context}] {err}"
    print(msg)
    try:
        DATA_DIR.mkdir(parents=True, exist_ok=True)
        with (DATA_DIR / "server.log").open("a", encoding="utf-8") as fh:
            fh.write(msg + "\n")
    except OSError:
        pass


# ================= Egyptian Drugs Database (eg_drugs.sqlite + medicines.json fallback) =================

def get_sqlite_conn() -> sqlite3.Connection | None:
    if not SQLITE_DB_FILE.exists() or SQLITE_DB_FILE.stat().st_size == 0:
        return None
    conn = sqlite3.connect(str(SQLITE_DB_FILE), timeout=10)
    conn.row_factory = sqlite3.Row
    return conn


def get_medicines_count() -> int:
    conn = get_sqlite_conn()
    if conn:
        try:
            row = conn.execute("SELECT COUNT(*) FROM eg_drugs").fetchone()
            return int(row[0]) if row else 0
        except sqlite3.Error:
            pass
        finally:
            conn.close()
    return len(load_medicines_json())


def load_medicines_json() -> list[dict[str, Any]]:
    if not MEDICINES_FILE.exists():
        return []
    try:
        data = json.loads(MEDICINES_FILE.read_text(encoding="utf-8"))
        if isinstance(data, list):
            return data
        if isinstance(data, dict) and isinstance(data.get("medicines"), list):
            return data["medicines"]
    except (OSError, json.JSONDecodeError):
        pass
    return []


def _infer_form_from_name(name: str, arabic: str = "") -> str:
    text = f"{name} {arabic}".lower()
    if any(k in text for k in ("syrup", "susp", "شراب", "معلق")):
        return "شراب / معلق"
    if any(k in text for k in ("drops", "نقط")):
        return "نقط"
    if any(k in text for k in ("vial", "amp", "inj", "حقن", "فيال", "امبول")):
        return "حقن / أمبول"
    if any(k in text for k in ("cream", "oint", "gel", "كريم", "مرهم", "جل")):
        return "كريم / جل موضعي"
    if any(k in text for k in ("spray", "inhaler", "بخاخ")):
        return "بخاخ"
    if any(k in text for k in ("supp", "لبوس", "تحاميل")):
        return "لبوس"
    if any(k in text for k in ("cap", "كبسول")):
        return "كبسولات"
    if any(k in text for k in ("tab", "قرص", "أقراص")):
        return "أقراص"
    return "مستحضر دوائي"


def _extract_strength_label(name: str, arabic: str = "") -> str:
    """Extract a clean concentration/pack label for display in concentration chips."""
    m = re.search(
        r"(\d+(?:\.\d+)?\s*(?:mg|gm|g|mcg|iu|ml|%|مجم|جم|مل)(?:\s*/\s*\d*\s*(?:ml|5ml|مل))?)",
        f"{name} {arabic}",
        flags=re.IGNORECASE,
    )
    strength = m.group(1).strip() if m else ""
    form = _infer_form_from_name(name, arabic)
    if strength:
        return f"{strength} • {form}"
    return arabic or name


def _normalize_sqlite_row(row: sqlite3.Row | dict[str, Any]) -> dict[str, Any]:
    r = dict(row)
    name = str(r.get("name") or "").strip()
    arabic = str(r.get("arabic") or "").strip()
    price_raw = str(r.get("price") or "").strip()
    try:
        price_val: float | int | str | None = float(price_raw) if "." in price_raw else int(price_raw)
    except ValueError:
        price_val = price_raw or None

    uses_raw = str(r.get("uses") or "").strip()
    uses_list = [u.strip("•- \t") for u in re.split(r"[.\n]+", uses_raw) if len(u.strip()) > 6][:4]

    return {
        "id": f"eg-{r.get('id')}",
        "db_id": r.get("id"),
        "trade_name": name.title() if name.islower() else name,
        "raw_name": name,
        "arabic_name": arabic,
        "active_ingredient": str(r.get("active") or "").strip(),
        "company": str(r.get("company") or "").strip().title(),
        "price": price_val,
        "oldprice": str(r.get("oldprice") or "").strip() or None,
        "currency": "ج.م",
        "barcode": str(r.get("barcode") or "").strip(),
        "form": _infer_form_from_name(name, arabic),
        "strength_label": _extract_strength_label(name, arabic),
        "description": str(r.get("description") or "").strip(),
        "uses_list": uses_list,
        "licensed": True,
        "registration_no": f"EDA-EG-{r.get('id')}",
    }


def _extract_brand_prefix(name: str) -> str:
    """Extract the base brand prefix before dosage/pack tokens (e.g. 'augmentin 1 gm' -> 'augmentin')."""
    clean = re.sub(r"\([^)]*\)", " ", name.lower())
    tokens = re.findall(r"[a-z0-9]+", clean)
    prefix: list[str] = []
    for tok in tokens:
        if any(ch.isdigit() for ch in tok) or tok in FORM_STOP_WORDS:
            break
        prefix.append(tok)
        if len(prefix) >= 2:
            break
    if not prefix and tokens:
        prefix = [tokens[0]]
    return " ".join(prefix)


def get_related_concentrations(med: dict[str, Any], limit: int = 12) -> list[dict[str, Any]]:
    """Find all registered concentrations and forms for the same brand in eg_drugs.sqlite."""
    conn = get_sqlite_conn()
    if not conn:
        return []
    raw_name = med.get("raw_name") or med.get("trade_name") or ""
    brand = _extract_brand_prefix(raw_name)
    if len(brand) < 3:
        conn.close()
        return []

    try:
        rows = conn.execute(
            "SELECT id, name, arabic, active, company, price, barcode, description "
            "FROM eg_drugs WHERE name LIKE ? ORDER BY length(name) ASC LIMIT 40",
            (f"{brand}%",),
        ).fetchall()
    except sqlite3.Error:
        rows = []
    finally:
        conn.close()

    results: list[dict[str, Any]] = []
    seen_keys: set[str] = set()
    for row in rows:
        item = _normalize_sqlite_row(row)
        dedupe_key = f"{item['raw_name'].lower()}|{item['price']}"
        if dedupe_key in seen_keys:
            continue
        seen_keys.add(dedupe_key)
        results.append(
            {
                "id": item["id"],
                "trade_name": item["trade_name"],
                "arabic_name": item["arabic_name"],
                "active_ingredient": item["active_ingredient"],
                "price": item["price"],
                "currency": item["currency"],
                "company": item["company"],
                "barcode": item["barcode"],
                "form": item["form"],
                "label": item["strength_label"],
            }
        )
        if len(results) >= limit:
            break
    return results


def _build_arabic_query_variants(q: str) -> list[str]:
    norm = normalize_text(q)
    variants = [norm]
    # Handle common Egyptian transliteration variants (e.g. بانادول / بنادول)
    if "بانادول" in norm:
        variants.append(norm.replace("بانادول", "بنادول"))
    if "بنادول" in norm:
        variants.append(norm.replace("بنادول", "بانادول"))
    return [v for v in dict.fromkeys(variants) if v]


def search_medicines(query: str, limit: int = 15) -> list[dict[str, Any]]:
    """Fast search across 27,617+ Egyptian drugs in eg_drugs.sqlite (with JSON fallback)."""
    q_clean = query.strip()
    conn = get_sqlite_conn()
    if conn:
        try:
            if not q_clean:
                rows = conn.execute("SELECT * FROM eg_drugs LIMIT ?", (limit,)).fetchall()
                return [_normalize_sqlite_row(r) for r in rows]

            if re.fullmatch(r"\d{6,16}", q_clean):
                rows = conn.execute("SELECT * FROM eg_drugs WHERE barcode = ? LIMIT ?", (q_clean, limit)).fetchall()
                if rows:
                    return [_normalize_sqlite_row(r) for r in rows]

            variants = _build_arabic_query_variants(q_clean)
            collected: dict[int, sqlite3.Row] = {}
            for v in variants:
                tokens = [t for t in v.split() if len(t) >= 2]
                if not tokens:
                    tokens = [v]
                # Prefix match first on name / arabic / active
                like_first = f"{tokens[0]}%"
                like_any = f"%{tokens[0]}%"
                sql = (
                    "SELECT * FROM eg_drugs WHERE name LIKE ? OR arabic LIKE ? OR active LIKE ? "
                    "ORDER BY CASE WHEN name LIKE ? OR arabic LIKE ? THEN 0 ELSE 1 END, length(name) ASC LIMIT 80"
                )
                candidates = conn.execute(sql, (like_any, like_any, like_any, like_first, like_first)).fetchall()
                for row in candidates:
                    blob = normalize_text(f"{row['name']} {row['arabic']} {row['active']} {row['company']}")
                    if all(t in blob for t in tokens):
                        collected[row["id"]] = row
                        if len(collected) >= limit:
                            break
                if len(collected) >= limit:
                    break
            return [_normalize_sqlite_row(r) for r in list(collected.values())[:limit]]
        except sqlite3.Error as exc:
            log_server_error("search_medicines/sqlite", exc)
        finally:
            conn.close()

    # Fallback to medicines.json
    medicines = load_medicines_json()
    q_norm = normalize_text(q_clean)
    if not q_norm:
        return medicines[:limit]
    tokens = q_norm.split()
    out = []
    for med in medicines:
        blob = normalize_text(
            f"{med.get('trade_name','')} {med.get('arabic_name','')} {med.get('active_ingredient','')} {med.get('keywords','')} {med.get('barcode','')}"
        )
        if q_norm in blob or all(t in blob for t in tokens):
            out.append(med)
    return out[:limit]


def find_medicine_match(
    query: str = "",
    barcode: str = "",
    active_ingredient: str = "",
) -> dict[str, Any] | None:
    """Find best matching medicine in eg_drugs.sqlite or medicines.json."""
    clean_barcode = re.sub(r"\s+", "", barcode or "")
    conn = get_sqlite_conn()
    if conn:
        try:
            if clean_barcode:
                row = conn.execute("SELECT * FROM eg_drugs WHERE barcode = ? LIMIT 1", (clean_barcode,)).fetchone()
                if row:
                    return _normalize_sqlite_row(row)

            q_norm = normalize_text(query)
            if q_norm:
                variants = _build_arabic_query_variants(q_norm)
                for v in variants:
                    # Try full prefix first
                    row = conn.execute(
                        "SELECT * FROM eg_drugs WHERE name LIKE ? OR arabic LIKE ? ORDER BY length(name) ASC LIMIT 1",
                        (f"{v}%", f"{v}%"),
                    ).fetchone()
                    if row:
                        return _normalize_sqlite_row(row)

                # Token-scored search
                tokens = [t for t in q_norm.split() if len(t) >= 2]
                if tokens:
                    # Prefer first non-numeric brand word
                    brand_tok = next((t for t in tokens if not t.isdigit()), tokens[0])
                    candidates = conn.execute(
                        "SELECT * FROM eg_drugs WHERE name LIKE ? OR arabic LIKE ? LIMIT 120",
                        (f"%{brand_tok}%", f"%{brand_tok}%"),
                    ).fetchall()
                    best_row = None
                    best_score = 0
                    for cand in candidates:
                        primary = normalize_text(f"{cand['name']} {cand['arabic']}")
                        blob = normalize_text(f"{cand['name']} {cand['arabic']} {cand['active']}")
                        score = sum(3 for t in tokens if t in primary)
                        score += sum(1 for t in tokens if t in blob)
                        if active_ingredient and normalize_text(active_ingredient) in blob:
                            score += 2
                        if score > best_score:
                            best_score = score
                            best_row = cand
                    if best_row and best_score >= 3:
                        return _normalize_sqlite_row(best_row)
        except sqlite3.Error as exc:
            log_server_error("find_medicine_match/sqlite", exc)
        finally:
            conn.close()

    # Fallback to medicines.json
    for med in load_medicines_json():
        if clean_barcode and str(med.get("barcode", "")).strip() == clean_barcode:
            return med
    q_norm = normalize_text(query)
    if not q_norm:
        return None
    for med in load_medicines_json():
        primary = normalize_text(f"{med.get('trade_name','')} {med.get('arabic_name','')}")
        if q_norm in primary or primary in q_norm:
            return med
    return None


def infer_safety_profile(med: dict[str, Any] | None, active: str) -> dict[str, Any]:
    """Build baseline safety cards (kids, elderly, drive_travel, pregnancy, breastfeeding)."""
    text = normalize_text(f"{(med or {}).get('raw_name', '')} {(med or {}).get('description', '')} {active}")

    # Kids
    if any(k in text for k in ("baby", "infant", "pediatric", "شراب", "نقط")):
        kids = {"l": "caution", "badge": "حسب الوزن والطبيب", "t": "تُحدد الجرعة للأطفال حسب الوزن وإرشاد الطبيب"}
    elif any(k in text for k in ("1000", "1 gm", "1gm", "cipro", "bisoprolol", "diclofenac 100")):
        kids = {"l": "avoid", "badge": "لا", "t": "هذا التركيز غير مناسب للأطفال غالباً؛ راجع طبيب الأطفال"}
    else:
        kids = {"l": "caution", "badge": "حسب الوزن والطبيب", "t": "راجع الطبيب أو الصيدلي لتحديد مناسبته لعمر ووزن الطفل"}

    # Elderly
    if any(k in text for k in ("diclofenac", "ibuprofen", "naproxen", "pseudoephedrine", "bisoprolol", "metformin")):
        elderly = {"l": "caution", "badge": "يتطلب حذر", "t": "يُستخدم بحذر لكبار السن مع متابعة الضغط والكلى والمعدة"}
    else:
        elderly = {"l": "safe", "badge": "نعم غالباً", "t": "مناسب غالباً بالجرعة المعتادة مع مراعاة وظائف الكلى والكبد"}

    # Travel & Driving
    if any(k in text for k in ("chlorpheniramine", "brompheniramine", "cetirizine", "oxomemazine", "diphenhydramine", "tramadol", "diazepam", "muscle relax")):
        drive = {"l": "avoid", "badge": "يسبب النعاس أو الدوار", "t": "قد يسبب النعاس والدوخة؛ تجنب القيادة أو السفر منفرداً بعده"}
    elif any(k in text for k in ("diclofenac", "ibuprofen", "metronidazole", "ciprofloxacin")):
        drive = {"l": "caution", "badge": "بحذر", "t": "قد يسبب دواراً خفيفاً لدى البعض؛ تأكد من استجابتك قبل القيادة"}
    else:
        drive = {"l": "safe", "badge": "آمن للقيادة والسفر", "t": "لا يسبب النعاس عادةً وآمن أثناء السفر والقيادة"}

    # Pregnancy & Breastfeeding separated clearly
    if any(k in text for k in ("isotretinoin", "warfarin", "methotrexate", "ciprofloxacin", "levofloxacin", "diclofenac", "ibuprofen", "pseudoephedrine", "aspirin", "metronidazole")):
        pregnancy = {"l": "avoid", "badge": "ممنوع / حذر شديد", "t": "قد يسبب مخاطر على الجنين خاصة في فترات معينة من الحمل؛ ممنوع دون قرار طبيب النساء"}
        breastfeeding = {"l": "caution", "badge": "يُستشار الطبيب", "t": "قد يُفرز الدواء بنسبة في لبن الأم؛ يجب تقييم البديل الأكثر أماناً مع الطبيب"}
    elif any(k in text for k in ("paracetamol", "acetaminophen")) and "pseudoephedrine" not in text and "caffeine" not in text:
        pregnancy = {"l": "safe", "badge": "آمن تحت إشراف طبي", "t": "الباراسيتامول يُعد الخيار الأكثر أماناً للحمل عند اللزوم وبأقل جرعة فعالة"}
        breastfeeding = {"l": "safe", "badge": "آمن للمرضع غالباً", "t": "يُفرز بكميات ضئيلة جداً في لبن الأم ويُعتبر آمناً غالباً أثناء الرضاعة"}
    elif any(k in text for k in ("amoxicillin", "clavulanic", "azithromycin")):
        pregnancy = {"l": "caution", "badge": "آمن تحت إشراف طبي", "t": "يُصنف غالباً ضمن الخيارات المقبولة أثناء الحمل عند وجود ضرورة بوصفة طبية"}
        breastfeeding = {"l": "caution", "badge": "تحت إشراف طبي", "t": "تنتقل كميات بسيطة منه إلى لبن الأم؛ استشيري الطبيب قبل تناوله"}
    else:
        pregnancy = {"l": "caution", "badge": "يُستخدم بحذر شديد", "t": "لا تتوفّر بيانات أمان مطلقة دون فحص؛ يُستخدم فقط تحت إشراف طبيب النساء"}
        breastfeeding = {"l": "caution", "badge": "يُستخدم بحذر", "t": "قد يمر جزء من المادة الفعالة في لبن الأم؛ استشيري الطبيب للمتابعة"}

    return {
        "kids": kids,
        "elderly": elderly,
        "drive_travel": drive,
        "pregnancy_safety": pregnancy,
        "breastfeeding_safety": breastfeeding,
    }


def parse_expiry_is_expired(expiry_str: str) -> bool | None:
    """Check if an expiry date string (e.g. '08/2025', '2024-11', '03/27') is expired."""
    if not expiry_str:
        return None
    s = expiry_str.strip()
    now = datetime.now()
    m = re.search(r"\b(20\d{2})[/\-.](\d{1,2})\b", s)
    if m:
        year, month = int(m.group(1)), int(m.group(2))
        if 1 <= month <= 12:
            return (year, month) < (now.year, now.month)
    m = re.search(r"\b(\d{1,2})[/\-.](20\d{2})\b", s)
    if m:
        month, year = int(m.group(1)), int(m.group(2))
        if 1 <= month <= 12:
            return (year, month) < (now.year, now.month)
    m = re.search(r"\b(\d{1,2})[/\-.](\d{2})\b", s)
    if m:
        month, year = int(m.group(1)), 2000 + int(m.group(2))
        if 1 <= month <= 12:
            return (year, month) < (now.year, now.month)
    return None


def call_gemini(
    parts: list[dict[str, Any]],
    system_instruction: str | None = None,
    json_mode: bool = False,
) -> dict[str, Any]:
    """Call Gemini generateContent REST API (supports Vertex AI Express & Google AI Studio)."""
    global _GEMINI_WORKING_ROUTE
    api_key = get_gemini_key()
    if not api_key:
        raise RuntimeError("MISSING_GEMINI_API_KEY")

    model = get_gemini_model()
    payload: dict[str, Any] = {
        "contents": [{"role": "user", "parts": parts}],
        "generationConfig": {"temperature": 0.2},
    }
    if system_instruction:
        payload["systemInstruction"] = {"parts": [{"text": system_instruction}]}
    if json_mode:
        payload["generationConfig"]["responseMimeType"] = "application/json"

    encoded_payload = json.dumps(payload).encode("utf-8")
    headers = {"Content-Type": "application/json", "x-goog-api-key": api_key}

    body: dict[str, Any] | None = None
    last_error = ""

    def try_route(provider: str, candidate_model: str) -> tuple[dict[str, Any] | None, int | None, str]:
        url = build_gemini_url(api_key, candidate_model, provider=provider)
        req = urllib.request.Request(url, data=encoded_payload, headers=headers, method="POST")
        try:
            with urllib.request.urlopen(req, timeout=35) as resp:
                return json.loads(resp.read().decode("utf-8")), 200, ""
        except urllib.error.HTTPError as exc:
            err_text = exc.read().decode("utf-8", errors="ignore")
            return None, exc.code, f"GEMINI_HTTP_{exc.code}: {err_text[:300]}"
        except TimeoutError:
            return None, 408, "GEMINI_TIMEOUT"
        except urllib.error.URLError as exc:
            raise RuntimeError(f"GEMINI_NETWORK_ERROR: {exc.reason}") from exc

    if _GEMINI_WORKING_ROUTE:
        res_body, code, err = try_route(*_GEMINI_WORKING_ROUTE)
        if res_body is not None:
            body = res_body
        else:
            last_error = err
            _GEMINI_WORKING_ROUTE = None

    if body is None:
        providers, models = _gemini_provider_and_model_lists(api_key, model)
        for provider in providers:
            for candidate_model in models:
                res_body, code, err = try_route(provider, candidate_model)
                if res_body is not None:
                    body = res_body
                    _GEMINI_WORKING_ROUTE = (provider, candidate_model)
                    break
                last_error = err
                if code in (401, 403):
                    break
                if code not in (404, 408):
                    raise RuntimeError(last_error)
            if body is not None:
                break

    if body is None:
        raise RuntimeError(last_error or "GEMINI_NO_WORKING_ENDPOINT")

    candidates = body.get("candidates") or []
    if not candidates:
        raise RuntimeError("GEMINI_EMPTY_RESPONSE")
    text_parts = candidates[0].get("content", {}).get("parts", [])
    text = "".join(p.get("text", "") for p in text_parts).strip()
    if not json_mode:
        return {"text": text}

    cleaned = re.sub(r"^```(?:json)?\s*|\s*```$", "", text, flags=re.IGNORECASE | re.DOTALL).strip()
    try:
        parsed = json.loads(cleaned)
    except json.JSONDecodeError:
        match = re.search(r"\{.*\}", cleaned, flags=re.DOTALL)
        if not match:
            raise
        parsed = json.loads(match.group(0))
    if isinstance(parsed, list):
        parsed = parsed[0] if parsed and isinstance(parsed[0], dict) else {}
    return parsed if isinstance(parsed, dict) else {}


def _strip_data_url(image_b64: str, default_mime: str = "image/jpeg") -> tuple[str, str]:
    mime_type = default_mime or "image/jpeg"
    if image_b64.startswith("data:"):
        header, _, raw_b64 = image_b64.partition(",")
        image_b64 = raw_b64
        if ";" in header and ":" in header:
            mime_type = header.split(":", 1)[1].split(";", 1)[0]
    return image_b64, mime_type


def _preferred_language(code: str) -> str:
    """Resolve the UI language to a fixed prompt value (never trust arbitrary prompt text)."""
    languages = {
        "ar-EG": "Arabic (Egyptian dialect)", "ar": "Modern Standard Arabic",
        "en": "English", "es": "Spanish", "de": "German", "fr": "French",
        "it": "Italian", "pt": "Portuguese", "zh": "Simplified Chinese",
        "ja": "Japanese", "ko": "Korean", "tr": "Turkish", "ru": "Russian",
        "hi": "Hindi", "ur": "Urdu",
    }
    return languages.get(code, "Arabic (Egyptian dialect)")


def analyze_drug_with_gemini(
    image_b64: str | None = None,
    mime_type: str = "image/jpeg",
    medicine_name: str = "",
    active_ingredient: str = "",
    barcode: str = "",
    language: str = "ar-EG",
) -> dict[str, Any]:
    """Extract medicine box fields and generate structured Arabic safety summary."""
    today_str = datetime.now().strftime("%Y-%m-%d")
    output_language = _preferred_language(language)
    prompt = f"""
أنت صيدلي خبير ومختص قراءة بيانات عبوات الأدوية (OCR) في تطبيق Mid Scan في مصر. تاريخ اليوم هو {today_str}.
اكتب الشروحات الطبية الموجهة للمستخدم باللغة التالية: {output_language}. أبقِ أسماء العلامات التجارية ورقم التشغيلة والباركود والتواريخ كما تظهر على العبوة، ولا تترجم أسماء العلامات التجارية. أبقِ مفاتيح JSON وقيم status التقنية كما هي.
كل النصوص الظاهرة للمستخدم، بما فيها شارات الأمان، يجب أن تكون باللغة المحددة؛ أبقِ فقط المفاتيح التقنية وقيم l باللغة الإنجليزية كما هي.
المطلوب بدقة إلزامية:
1) إذا أُرفقت صورة علبة دواء أو شريط أو باركود، افحص كل زوايا وجوانب الصورة بدقة (بما في ذلك الخط المنقط أو المحفور أو المطبوع بالحبر الخفيف):
   - medicine_name: الاسم التجاري بالإنجليزية كما يظهر
   - arabic_name: الاسم بالعربية
   - active_ingredient: المادة الفعالة والتركيز
   - form: الشكل الدوائي
   - batch_number: اقرأ رقم التشغيلة المطبوع أو المحفور (ابحث عن Batch / B.No / Lot / L / تشغيلة). أرجع القيمة نصاً صريحاً دائماً، وإذا لم يكن ظاهراً في الصورة أرجع بالضبط: "غير واضح في الصورة - صوّر جانب العلبة"
   - expiry_date: اقرأ تاريخ انتهاء الصلاحية المطبوع أو المحفور (ابحث عن EXP / E / Exp. Date / انتهاء، مثل "08/2027" أو "2027-08"). أرجع القيمة نصاً صريحاً دائماً، وإذا لم يكن ظاهراً في الصورة أرجع بالضبط: "غير واضح في الصورة - صوّر جانب العلبة"
   - is_expired: true إذا كان التاريخ منتهياً مقارنة بـ {today_str}، وإلا false
   - barcode: رقم الباركود إن ظهر
2) إذا لم تُرفق صورة، اعتمد على: الاسم "{medicine_name}"، المادة الفعالة "{active_ingredient}"، الباركود "{barcode}"، وضع في batch_number و expiry_date القيمة "غير متوفر في البحث النصي".
3) قدّم ملخصاً طبياً مبسطاً باللغة المحددة أعلاه يشمل:
   - benefits: 2-3 فوائد رئيسية
   - uses: 3 دواعي استعمال شائعة
   - side_effects: 3 آثار جانبية وتحذيرات
   - dosage: {{"summary": "جرعة البالغين المعتادة باللغة المحددة", "every_hours": 8, "suggested_time": "08:00"}}
   - pregnancy_safety: {{"l": "safe|caution|avoid", "badge": "آمن تحت إشراف طبي|يُستخدم بحذر شديد|ممنوع أثناء الحمل", "t": "حالة الحمل مع ذكر السبب باختصار"}}
   - breastfeeding_safety: {{"l": "safe|caution|avoid", "badge": "آمن للمرضع|بحذر|غير آمن للمرضع", "t": "هل يُفرز الدواء في لبن الأم وهل هو آمن للمرضع أم لا"}}
   - safety: مؤشرات الفئات التالية بدقة:
       * kids: {{"l": "safe|caution|avoid", "badge": "نعم|لا|حسب الوزن والطبيب", "t": "توضيح قصير للأطفال"}}
       * elderly: {{"l": "safe|caution|avoid", "badge": "نعم|لا|يتطلب حذر", "t": "توضيح قصير لكبار السن"}}
       * drive_travel: {{"l": "safe|caution|avoid", "badge": "آمن للقيادة والسفر|بحذر|يسبب النعاس أو الدوار", "t": "هل يسبب النعاس/الدوار أم آمن للسفر والقيادة"}}

أعد النتيجة JSON فقط بهذا الهيكل الإلزامي (تأكد من وجود batch_number و expiry_date و pregnancy_safety و breastfeeding_safety دائماً):
{{
  "medicine_name": "",
  "arabic_name": "",
  "active_ingredient": "",
  "form": "",
  "batch_number": "غير واضح في الصورة - صوّر جانب العلبة",
  "expiry_date": "غير واضح في الصورة - صوّر جانب العلبة",
  "is_expired": false,
  "barcode": "",
  "benefits": [""],
  "uses": [""],
  "side_effects": [""],
  "dosage": {{"summary": "", "every_hours": 8, "suggested_time": "08:00"}},
  "pregnancy_safety": {{"l": "caution", "badge": "يُستخدم بحذر شديد", "t": ""}},
  "breastfeeding_safety": {{"l": "caution", "badge": "بحذر", "t": ""}},
  "safety": {{
    "kids": {{"l": "caution", "badge": "حسب الوزن والطبيب", "t": ""}},
    "elderly": {{"l": "caution", "badge": "يتطلب حذر", "t": ""}},
    "drive_travel": {{"l": "safe", "badge": "آمن للقيادة والسفر", "t": ""}}
  }}
}}
"""
    parts: list[dict[str, Any]] = [{"text": prompt}]
    if image_b64:
        parts.append({"inlineData": {"mimeType": mime_type or "image/jpeg", "data": image_b64}})
    return call_gemini(parts, json_mode=True)


def analyze_prescription_with_gemini(image_b64: str, mime_type: str = "image/jpeg", language: str = "ar-EG") -> dict[str, Any]:
    """Read handwritten/printed medical prescription via Gemini Vision."""
    output_language = _preferred_language(language)
    prompt = """
أنت صيدلي مصري خبير في قراءة الروشتات الطبية (خط الأطباء).
اكتب الشروحات والجرعات والملاحظات الموجهة للمستخدم باللغة التالية: __OUTPUT_LANGUAGE__. حافظ على اسم الدواء التجاري كما هو مكتوب في الروشتة أو العبوة، ولا تخمّن ترجمة اسم الدواء. أبقِ مفاتيح JSON كما هي.
اقرأ صورة الروشتة المرفقة بدقة واستخرج كل الأدوية المكتوبة فيها.
لكل دواء في الروشتة استخرج:
- raw_text: الاسم كما يبدو مكتوباً في الروشتة
- medicine_name: الاسم التجاري الإنجليزي المتداول في مصر (مثال: Augmentin, Panadol Extra, Cataflam)
- arabic_name: الاسم بالعربية
- concentration: التركيز أو الشكل المطلوب (مثال: 1 جم، 500 مجم، شراب)
- dosage_instruction: الجرعة وطريقة الاستعمال بلغة المستخدم المبسطة (مثال: قرص كل 12 ساعة بعد الأكل)
- use_summary: شرح مبسط بلغة المستخدم لاستخدام هذا الدواء وفائدته

أعد النتيجة JSON فقط بهذا الهيكل الدقيق:
{
  "medicines": [
    {
      "raw_text": "",
      "medicine_name": "",
      "arabic_name": "",
      "concentration": "",
      "dosage_instruction": "",
      "use_summary": ""
    }
  ],
  "doctor_notes": "ملاحظات عامة من الروشتة إن وجدت أو نصيحة للمريض",
  "confidence_note": "ملاحظة حول وضوح الخط مع التأكيد على مراجعة الصيدلي قبل الصرف"
}
""".replace("__OUTPUT_LANGUAGE__", output_language)
    parts = [
        {"text": prompt},
        {"inlineData": {"mimeType": mime_type or "image/jpeg", "data": image_b64}},
    ]
    return call_gemini(parts, json_mode=True)


def analyze_medical_image_with_gemini(
    image_b64: str,
    mime_type: str = "image/jpeg",
    scan_type: str = "auto",
    notes: str = "",
    language: str = "ar-EG",
) -> dict[str, Any]:
    """Analyze lab test report or bone X-Ray image via Gemini Vision."""
    hint = {
        "lab": "تحليل معملي (Lab Report)",
        "xray": "أشعة عظام (Bone X-Ray)",
    }.get(scan_type, "تحليل معملي أو أشعة عظام (حدد النوع تلقائياً من الصورة)")

    output_language = _preferred_language(language)
    prompt = f"""
أنت طبيب ومساعد تشخيصي توعوي في تطبيق Mid Scan.
اكتب العنوان والشرح والتوصيات باللغة التالية: {output_language}. أبقِ أسماء التحاليل والوحدات والأرقام الطبية كما في التقرير، وأبقِ قيم status التقنية كما هي.
نوع الفحص المطلوب تحليله: {hint}.
ملاحظات المريض: {notes or "لا توجد"}.

المطلوب بدقة:
1) حدد نوع الفحص الفعلي: "lab" أو "xray".
2) إذا كانت الصورة **تحليل معملي**:
   - استخرج اسم التحليل الرئيسي (title).
   - استخرج القيم الموجودة في التقرير داخل values كقائمة تحتوي كل منها على:
     * name: اسم العنصر/التحليل
     * value: القيمة المقروءة مع الوحدة
     * normal_range: المعدل الطبيعي المرجعي
     * status: "normal" أو "high" أو "low" أو "borderline"
     * explanation: شرح مبسط بلغة المستخدم لمعنى هذه النتيجة
3) إذا كانت الصورة **أشعة عظام (X-Ray)**:
   - حدد المنطقة الظاهرة في الأشعة (title، مثال: أشعة على مفصل الركبة / اليد).
   - اذكر الملاحظات البصرية الظاهرة بدقة وأمانة علمية داخل values (مثلاً: انتظام العظام، المسافة المفصلية، الاشتباه في شرخ أو كسر أو وضوح الفيلم) مع status ("normal" أو "borderline" أو "high" إذا استدعى فحصاً عاجلاً).
   - إذا كانت الصورة غير واضحة طبياً، اذكر ذلك بصراحة واطلب استشارة طبيب العظام ومراجعة تقرير الأشعة المعتمد.
4) اكتب summary (ملخص مبسط وواضح بلغة المستخدم) وrecommendations (خطوات ونصائح متابعة باللغة نفسها).

أعد النتيجة JSON فقط بهذا الهيكل:
{{
  "detected_type": "lab",
  "title": "",
  "values": [
    {{"name": "", "value": "", "normal_range": "", "status": "normal", "explanation": ""}}
  ],
  "summary": "",
  "recommendations": [""]
}}
"""
    parts = [
        {"text": prompt},
        {"inlineData": {"mimeType": mime_type or "image/jpeg", "data": image_b64}},
    ]
    return call_gemini(parts, json_mode=True)


# ================= Geolocation: Pharmacies & Diagnostic Labs =================

def haversine_km(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    r = 6371.0
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dp = math.radians(lat2 - lat1)
    dl = math.radians(lon2 - lon1)
    a = math.sin(dp / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2) ** 2
    return 2 * r * math.atan2(math.sqrt(a), math.sqrt(1 - a))


def reverse_geocode_area(lat: float, lng: float) -> str:
    """Resolve short Arabic area/city name from coordinates via OpenStreetMap Nominatim."""
    url = f"https://nominatim.openstreetmap.org/reverse?format=jsonv2&lat={lat}&lon={lng}&accept-language=ar"
    req = urllib.request.Request(url, headers={"User-Agent": "MidScan-MedicalApp/2.0"})
    try:
        with urllib.request.urlopen(req, timeout=5) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        addr = data.get("address", {})
        parts = [
            addr.get("suburb") or addr.get("neighbourhood") or addr.get("town") or addr.get("city_district"),
            addr.get("city") or addr.get("state"),
        ]
        area = "، ".join(p for p in parts if p)
        return area or data.get("display_name", "").split(",")[0]
    except Exception:
        return ""


def fetch_nearby_places(lat: float, lng: float, place_type: str = "pharmacy", language: str = "ar-EG") -> tuple[list[dict[str, Any]], str]:
    """Query OpenStreetMap Overpass API for top 5 nearest pharmacies or diagnostic labs."""
    is_lab = place_type == "lab"
    if is_lab:
        overpass_query = (
            f'[out:json][timeout:12];'
            f'('
            f'node["healthcare"~"laboratory|medical_laboratory|diagnostics"](around:7000,{lat},{lng});'
            f'way["healthcare"~"laboratory|medical_laboratory|diagnostics"](around:7000,{lat},{lng});'
            f'node["name"~"معمل|تحاليل|المختبر|البرج|الفؤاد|رويال|ألفا|lab",i](around:7000,{lat},{lng});'
            f'way["name"~"معمل|تحاليل|المختبر|البرج|الفؤاد|رويال|ألفا|lab",i](around:7000,{lat},{lng});'
            f');'
            f'out center 25;'
        )
        default_name = "معمل تحاليل طبية"
        search_term = "معمل+تحاليل"
    else:
        overpass_query = (
            f'[out:json][timeout:12];'
            f'(node["amenity"="pharmacy"](around:5000,{lat},{lng});'
            f'way["amenity"="pharmacy"](around:5000,{lat},{lng}););'
            f'out center 25;'
        )
        default_name = "صيدلية قريبة"
        search_term = "pharmacy"

    req = urllib.request.Request(
        "https://overpass-api.de/api/interpreter",
        data=urllib.parse.urlencode({"data": overpass_query}).encode("utf-8"),
        headers={"User-Agent": "MidScan-MedicalApp/2.0"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=14) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        items = []
        seen = set()
        for el in data.get("elements", []):
            tags = el.get("tags", {})
            p_lat = el.get("lat") or el.get("center", {}).get("lat")
            p_lng = el.get("lon") or el.get("center", {}).get("lon")
            if p_lat is None or p_lng is None:
                continue
            dist_km = haversine_km(lat, lng, float(p_lat), float(p_lng))
            locale = re.sub(r"[^a-z]", "", str(language).split("-")[0].lower())[:3]
            localized_name = tags.get(f"name:{locale}") if locale and locale not in ("ar", "ur") else None
            name = localized_name or tags.get("name") or tags.get("name:ar") or default_name
            dedupe = f"{name}|{round(float(p_lat), 4)}|{round(float(p_lng), 4)}"
            if dedupe in seen:
                continue
            seen.add(dedupe)
            addr_parts = [tags.get("addr:street"), tags.get("addr:suburb") or tags.get("addr:city")]
            addr = "، ".join(p for p in addr_parts if p) or "بالقرب من موقعك المحفوظ"
            phone = tags.get("phone") or tags.get("contact:phone") or ""
            dist_txt = f"يبعد {int(dist_km * 1000)} متر" if dist_km < 1 else f"يبعد {dist_km:.2f} كم"
            items.append(
                {
                    "name": name,
                    "address": addr,
                    "phone": phone,
                    "lat": float(p_lat),
                    "lng": float(p_lng),
                    "distance_km": round(dist_km, 2),
                    "distance_text": dist_txt,
                    "open_hours": tags.get("opening_hours", "تحقق من مواعيد العمل"),
                    "maps_url": f"https://www.google.com/maps/dir/?api=1&destination={p_lat},{p_lng}",
                }
            )
        items.sort(key=lambda x: x["distance_km"])
        if items:
            return items[:5], "osm"
    except Exception:
        pass

    fallback_title = "أقرب معامل التحاليل على خرائط جوجل" if is_lab else "أقرب الصيدليات على خرائط جوجل"
    fallback_addr = "اضغط 'فتح الاتجاهات' لعرض أقرب المعامل حول موقعك" if is_lab else "اضغط 'فتح الاتجاهات' لعرض الصيدليات المفتوحة حول موقعك"
    return [
        {
            "name": fallback_title,
            "address": fallback_addr,
            "phone": "",
            "lat": lat,
            "lng": lng,
            "distance_km": 0.3,
            "distance_text": "بحث مباشر GPS",
            "open_hours": "Google Maps",
            "maps_url": f"https://www.google.com/maps/search/{search_term}/@{lat},{lng},15z",
        }
    ], "fallback"


# ================= User Persistence =================

def load_users_db() -> dict[str, Any]:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    if not USERS_FILE.exists():
        return {"users": {}}
    try:
        return json.loads(USERS_FILE.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {"users": {}}


def save_users_db(db: dict[str, Any]) -> None:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    USERS_FILE.write_text(json.dumps(db, ensure_ascii=False, indent=2), encoding="utf-8")


# ================= HTTP Handler =================

class MidScanHandler(BaseHTTPRequestHandler):
    server_version = "MidScanHTTP/2.0"

    def log_message(self, format: str, *args: Any) -> None:
        print(f"[{datetime.now().strftime('%H:%M:%S')}] {format % args}")

    def send_json(self, status: int, payload: Any) -> None:
        raw = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(raw)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
        self.send_header("Access-Control-Allow-Headers", "Content-Type")
        self.end_headers()
        self.wfile.write(raw)

    def do_OPTIONS(self) -> None:
        self.send_response(HTTPStatus.NO_CONTENT)
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
        self.send_header("Access-Control-Allow-Headers", "Content-Type")
        self.end_headers()

    def read_json_body(self) -> dict[str, Any]:
        length = int(self.headers.get("Content-Length", "0") or 0)
        if length <= 0 or length > 20 * 1024 * 1024:
            return {}
        raw = self.rfile.read(length)
        return json.loads(raw.decode("utf-8"))

    def do_GET(self) -> None:
        parsed = urllib.parse.urlparse(self.path)
        path = parsed.path

        if path == "/api/config":
            api_key = get_gemini_key()
            self.send_json(
                HTTPStatus.OK,
                {
                    "geminiConfigured": bool(api_key),
                    "provider": get_gemini_provider(api_key) if api_key else None,
                    "model": get_gemini_model(),
                    "medicinesCount": get_medicines_count(),
                    "sqliteLoaded": SQLITE_DB_FILE.exists(),
                },
            )
            return

        if path == "/api/medicines":
            qs = urllib.parse.parse_qs(parsed.query)
            q = (qs.get("q") or [""])[0]
            barcode = (qs.get("barcode") or [""])[0]
            if barcode:
                match = find_medicine_match(barcode=barcode)
                self.send_json(HTTPStatus.OK, {"items": [match] if match else []})
            else:
                self.send_json(HTTPStatus.OK, {"items": search_medicines(q)})
            return

        if path == "/api/user/data":
            qs = urllib.parse.parse_qs(parsed.query)
            email = (qs.get("email") or [""])[0].strip().lower()
            db = load_users_db()
            user = db["users"].get(email)
            if not user:
                self.send_json(HTTPStatus.NOT_FOUND, {"error": "المستخدم غير موجود"})
                return
            self.send_json(
                HTTPStatus.OK,
                {
                    "user": {"name": user["name"], "email": user["email"], "provider": user["provider"]},
                    "history": user.get("history", []),
                    "reminders": user.get("reminders", []),
                },
            )
            return

        rel = "index.html" if path in ("/", "") else path.lstrip("/")
        if rel not in PUBLIC_FILES:
            self.send_json(HTTPStatus.NOT_FOUND, {"error": "Not found"})
            return

        target = BASE_DIR / rel
        if not target.exists() and rel == "logo.png" and (BASE_DIR / "new_logo.png").exists():
            target = BASE_DIR / "new_logo.png"
        if not target.exists() and rel == "logo.jpg" and (BASE_DIR / "image_62b8922b.jpg").exists():
            target = BASE_DIR / "image_62b8922b.jpg"
        if not target.exists():
            self.send_json(HTTPStatus.NOT_FOUND, {"error": f"Missing file: {rel}"})
            return

        mime, _ = mimetypes.guess_type(str(target))
        content = target.read_bytes()
        self.send_response(HTTPStatus.OK)
        self.send_header(
            "Content-Type",
            f"{mime or 'application/octet-stream'}; charset=utf-8" if rel.endswith((".html", ".json")) else (mime or "application/octet-stream"),
        )
        self.send_header("Content-Length", str(len(content)))
        self.end_headers()
        self.wfile.write(content)

    def do_POST(self) -> None:
        parsed = urllib.parse.urlparse(self.path)
        path = parsed.path

        try:
            body = self.read_json_body()
        except json.JSONDecodeError:
            self.send_json(HTTPStatus.BAD_REQUEST, {"error": "بيانات JSON غير صالحة"})
            return

        try:
            if path == "/api/analyze":
                self.handle_analyze(body)
            elif path == "/api/analyze-prescription":
                self.handle_analyze_prescription(body)
            elif path == "/api/analyze-medical":
                self.handle_analyze_medical(body)
            elif path == "/api/chat":
                self.handle_chat(body)
            elif path == "/api/translate-ui":
                self.handle_translate_ui(body)
            elif path == "/api/pharmacies":
                self.handle_places(body, forced_type="pharmacy")
            elif path == "/api/labs":
                self.handle_places(body, forced_type="lab")
            elif path == "/api/places":
                self.handle_places(body)
            elif path == "/api/auth/login":
                self.handle_login(body)
            elif path == "/api/user/sync":
                self.handle_user_sync(body)
            else:
                self.send_json(HTTPStatus.NOT_FOUND, {"error": "Unknown endpoint"})
        except Exception as exc:
            log_server_error(f"POST {path}", traceback.format_exc())
            self.send_json(HTTPStatus.INTERNAL_SERVER_ERROR, {"error": f"خطأ داخلي في الخادم: {exc}"})

    def handle_analyze(self, body: dict[str, Any]) -> None:
        image_b64, mime_type = _strip_data_url(_clean_str(body.get("imageBase64")), _clean_str(body.get("mimeType"), "image/jpeg"))
        barcode = _clean_str(body.get("barcode"))
        query_name = _clean_str(body.get("medicineName"))
        active_ing = _clean_str(body.get("activeIngredient"))
        file_name_hint = _clean_str(body.get("fileName"))

        # Check database immediately when searched/scanned by name or barcode
        pre_match = find_medicine_match(query=query_name, barcode=barcode, active_ingredient=active_ing)
        if pre_match and not image_b64:
            query_name = query_name or pre_match.get("trade_name", "")
            active_ing = active_ing or pre_match.get("active_ingredient", "")

        ai_data: dict[str, Any] = {}
        ai_error = ""

        if get_gemini_key():
            try:
                ai_data = analyze_drug_with_gemini(
                    image_b64=image_b64 or None,
                    mime_type=mime_type,
                    medicine_name=query_name,
                    active_ingredient=active_ing,
                    barcode=barcode,
                    language=_clean_str(body.get("language"), "ar-EG"),
                )
                if not isinstance(ai_data, dict):
                    ai_data = {}
            except Exception as exc:
                ai_error = str(exc)
                log_server_error("handle_analyze/gemini", ai_error)
        else:
            ai_error = "MISSING_GEMINI_API_KEY"

        extracted_name = _clean_str(ai_data.get("medicine_name"), query_name)
        extracted_ar = _clean_str(ai_data.get("arabic_name"))
        extracted_active = _clean_str(ai_data.get("active_ingredient"), active_ing)
        extracted_barcode = _clean_str(ai_data.get("barcode"), barcode)
        missing_ocr_msg = "غير واضح في الصورة - صوّر جانب العلبة" if image_b64 else "غير متوفر في البحث النصي"
        batch_no = _clean_str(ai_data.get("batch_number"), missing_ocr_msg)
        expiry_date = _clean_str(ai_data.get("expiry_date"), missing_ocr_msg)

        parsed_exp = parse_expiry_is_expired(expiry_date)
        is_expired = parsed_exp if parsed_exp is not None else bool(ai_data.get("is_expired", False))

        med_match = (
            pre_match
            or find_medicine_match(
                query=f"{extracted_name} {extracted_ar}".strip(),
                barcode=extracted_barcode,
                active_ingredient=extracted_active,
            )
            or (find_medicine_match(query=extracted_ar) if extracted_ar else None)
            or (find_medicine_match(query=query_name) if query_name else None)
            or (find_medicine_match(query=Path(file_name_hint).stem.replace("_", " ").replace("-", " ")) if file_name_hint else None)
        )

        licensed = bool(med_match and med_match.get("licensed", True))
        display_name = (
            (med_match.get("arabic_name") or med_match.get("trade_name"))
            if med_match
            else (extracted_ar or extracted_name or (f"باركود {extracted_barcode}" if extracted_barcode else "دواء غير محدد"))
        )
        trade_name = (med_match.get("trade_name") if med_match else extracted_name) or display_name
        final_active = (
            (med_match.get("active_ingredient") if med_match else "")
            or extracted_active
            or "غير محددة — تأكد من النشرة أو الصيدلي"
        )

        concentrations = get_related_concentrations(med_match) if med_match else []

        default_dosage = {
            "summary": "تُحدد الجرعة ومواعيدها حسب إرشاد الطبيب أو الصيدلي والنشرة الداخلية للدواء.",
            "every_hours": 8,
            "suggested_time": "08:00",
        }
        dosage = ai_data.get("dosage") if isinstance(ai_data.get("dosage"), dict) else default_dosage

        base_safety = infer_safety_profile(med_match, final_active)
        ai_safety = ai_data.get("safety") if isinstance(ai_data.get("safety"), dict) else {}
        safety = {
            "kids": ai_safety.get("kids") if isinstance(ai_safety.get("kids"), dict) else base_safety["kids"],
            "elderly": ai_safety.get("elderly") if isinstance(ai_safety.get("elderly"), dict) else base_safety["elderly"],
            "drive_travel": ai_safety.get("drive_travel") if isinstance(ai_safety.get("drive_travel"), dict) else base_safety["drive_travel"],
        }
        pregnancy_safety = (
            ai_data.get("pregnancy_safety")
            if isinstance(ai_data.get("pregnancy_safety"), dict) and ai_data["pregnancy_safety"].get("t")
            else base_safety["pregnancy_safety"]
        )
        breastfeeding_safety = (
            ai_data.get("breastfeeding_safety")
            if isinstance(ai_data.get("breastfeeding_safety"), dict) and ai_data["breastfeeding_safety"].get("t")
            else base_safety["breastfeeding_safety"]
        )
        # Combined pregnancy & breastfeeding status for the 4th card
        rank = {"avoid": 2, "caution": 1, "safe": 0}
        worst = pregnancy_safety if rank.get(pregnancy_safety.get("l", "caution"), 1) >= rank.get(breastfeeding_safety.get("l", "caution"), 1) else breastfeeding_safety
        safety["preg_lact"] = {
            "l": worst.get("l", "caution"),
            "badge": pregnancy_safety.get("badge", "بحذر"),
            "t": f"الحمل: {pregnancy_safety.get('t', '')} | الرضاعة: {breastfeeding_safety.get('t', '')}",
        }

        db_uses = (med_match.get("uses_list") if med_match else None) or []
        fallback_benefits = (
            [
                f"دواء مسجل في مصر يحتوي على المادة الفعالة: {final_active}.",
                f"الشكل الدوائي: {med_match.get('form', 'مستحضر دوائي')} من إنتاج {med_match.get('company', 'شركة مرخصة')}.",
            ]
            if med_match
            else ["تم الفحص عبر الوضع الاحتياطي المحلي. تأكد من قراءة النشرة الداخلية أو سؤال الصيدلي."]
        )
        fallback_uses = db_uses or [f"يُستخدم وفق دواعي استعمال المادة الفعالة ({final_active}) بإشراف الطبيب أو الصيدلي."]
        fallback_sides = [
            "راقب أي أعراض تحسس أو دوار وتوقف عن التناول عند ظهور طفح جلدي أو ضيق تنفس.",
            "التزم بالجرعة المقررة ولا تتناول جرعة مضاعفة دون استشارة طبية.",
        ]

        benefits = ai_data.get("benefits") if isinstance(ai_data.get("benefits"), list) and ai_data.get("benefits") else fallback_benefits
        uses = ai_data.get("uses") if isinstance(ai_data.get("uses"), list) and ai_data.get("uses") else fallback_uses
        side_effects = ai_data.get("side_effects") if isinstance(ai_data.get("side_effects"), list) and ai_data.get("side_effects") else fallback_sides

        result = {
            "id": med_match.get("id") if med_match else f"scan-{secrets.token_hex(4)}",
            "name": display_name,
            "trade_name": trade_name,
            "form": (med_match.get("form") if med_match else _clean_str(ai_data.get("form"))) or "مستحضر دوائي",
            "licensed": licensed,
            "price": med_match.get("price") if med_match else None,
            "oldprice": med_match.get("oldprice") if med_match else None,
            "currency": (med_match.get("currency") if med_match else "ج.م") or "ج.م",
            "company": med_match.get("company") if med_match else None,
            "registration_no": med_match.get("registration_no") if med_match else None,
            "batch_number": batch_no,
            "expiry_date": expiry_date,
            "batch": batch_no,
            "exp": expiry_date,
            "is_expired": is_expired,
            "barcode": extracted_barcode,
            "active": final_active,
            "description": (med_match.get("description") if med_match else "") or "",
            "concentrations": concentrations,
            "benefits": benefits,
            "uses": uses,
            "side_effects": side_effects,
            "dosage": dosage,
            "pregnancy_safety": pregnancy_safety,
            "breastfeeding_safety": breastfeeding_safety,
            "safe": safety,
            "ai_status": "ok" if not ai_error else "fallback",
            "ai_error": ai_error,
        }
        self.send_json(HTTPStatus.OK, result)

    def handle_analyze_prescription(self, body: dict[str, Any]) -> None:
        image_b64, mime_type = _strip_data_url(_clean_str(body.get("imageBase64")), _clean_str(body.get("mimeType"), "image/jpeg"))
        if not image_b64:
            self.send_json(HTTPStatus.BAD_REQUEST, {"error": "يرجى إرفاق صورة الروشتة الطبية"})
            return

        ai_data: dict[str, Any] = {}
        ai_error = ""
        if get_gemini_key():
            try:
                ai_data = analyze_prescription_with_gemini(image_b64, mime_type, _clean_str(body.get("language"), "ar-EG"))
            except Exception as exc:
                ai_error = str(exc)
                log_server_error("handle_analyze_prescription", ai_error)
        else:
            ai_error = "MISSING_GEMINI_API_KEY"

        raw_meds = ai_data.get("medicines") if isinstance(ai_data.get("medicines"), list) else []
        enriched_meds = []
        for item in raw_meds:
            if not isinstance(item, dict):
                continue
            med_name = _clean_str(item.get("medicine_name"))
            ar_name = _clean_str(item.get("arabic_name"))
            conc = _clean_str(item.get("concentration"))
            search_q = f"{med_name} {conc}".strip() or med_name or ar_name
            match = find_medicine_match(query=search_q) or (find_medicine_match(query=med_name) if med_name else None)
            concs = get_related_concentrations(match, limit=6) if match else []
            enriched_meds.append(
                {
                    "raw_text": _clean_str(item.get("raw_text"), med_name or ar_name),
                    "medicine_name": (match.get("trade_name") if match else med_name) or ar_name,
                    "arabic_name": (match.get("arabic_name") if match else ar_name) or med_name,
                    "concentration": conc,
                    "dosage_instruction": _clean_str(item.get("dosage_instruction"), "راجع الصيدلي لتأكيد الجرعة الدقيقة"),
                    "use_summary": _clean_str(item.get("use_summary"), "دواء موصوف في الروشتة"),
                    "licensed": bool(match),
                    "price": match.get("price") if match else None,
                    "currency": "ج.م",
                    "company": match.get("company") if match else None,
                    "active": match.get("active_ingredient") if match else "",
                    "concentrations": concs,
                }
            )

        self.send_json(
            HTTPStatus.OK,
            {
                "medicines": enriched_meds,
                "doctor_notes": _clean_str(ai_data.get("doctor_notes"), "التزم بمواعيد الأدوية واستكمل الجرعة وفق إرشاد الطبيب."),
                "confidence_note": _clean_str(ai_data.get("confidence_note"), "يجب عرض الروشتة الأصلية على الصيدلي قبل صرف الأدوية للتأكد التام من الأسماء والتركيزات."),
                "ai_status": "ok" if not ai_error else "fallback",
                "ai_error": ai_error,
            },
        )

    def handle_analyze_medical(self, body: dict[str, Any]) -> None:
        image_b64, mime_type = _strip_data_url(_clean_str(body.get("imageBase64")), _clean_str(body.get("mimeType"), "image/jpeg"))
        scan_type = _clean_str(body.get("scanType"), "auto")
        notes = _clean_str(body.get("notes"))
        if not image_b64:
            self.send_json(HTTPStatus.BAD_REQUEST, {"error": "يرجى إرفاق صورة التحليل أو الأشعة"})
            return

        ai_data: dict[str, Any] = {}
        ai_error = ""
        if get_gemini_key():
            try:
                ai_data = analyze_medical_image_with_gemini(image_b64, mime_type, scan_type=scan_type, notes=notes, language=_clean_str(body.get("language"), "ar-EG"))
            except Exception as exc:
                ai_error = str(exc)
                log_server_error("handle_analyze_medical", ai_error)
        else:
            ai_error = "MISSING_GEMINI_API_KEY"

        values = ai_data.get("values") if isinstance(ai_data.get("values"), list) else []
        recs = ai_data.get("recommendations") if isinstance(ai_data.get("recommendations"), list) else []

        self.send_json(
            HTTPStatus.OK,
            {
                "detected_type": _clean_str(ai_data.get("detected_type"), scan_type if scan_type != "auto" else "lab"),
                "title": _clean_str(ai_data.get("title"), "نتيجة الفحص الطبي" if not ai_error else "تعذر تحليل الصورة بالذكاء الاصطناعي"),
                "values": values,
                "summary": _clean_str(
                    ai_data.get("summary"),
                    "يرجى التأكد من وضوح صورة التحليل أو الأشعة وتفعيل مفتاح GEMINI_API_KEY في ملف .env.",
                ),
                "recommendations": recs or ["اعرض النتيجة الأصلية وتقرير المعمل/الأشعة على الطبيب المختص للتشخيص الدقيق."],
                "disclaimer": "تنبيه طبي هام: هذه القراءة استرشادية بالذكاء الاصطناعي للمساعدة على الفهم الأولي فقط، ولا تُغني إطلاقاً عن استشارة الطبيب المختص.",
                "ai_status": "ok" if not ai_error else "fallback",
                "ai_error": ai_error,
            },
        )

    def handle_chat(self, body: dict[str, Any]) -> None:
        message = _clean_str(body.get("message"))
        language = _preferred_language(_clean_str(body.get("language"), "ar-EG"))
        image_data, image_mime = _strip_data_url(_clean_str(body.get("imageBase64")), _clean_str(body.get("mimeType"), "image/jpeg"))
        if len(image_data) > 12_000_000:
            self.send_json(HTTPStatus.REQUEST_ENTITY_TOO_LARGE, {"error": "Image is too large"})
            return
        history = body.get("history") or []
        context_drug = body.get("currentDrug")
        last_prescription = body.get("lastPrescription")
        if not message and not image_data:
            self.send_json(HTTPStatus.BAD_REQUEST, {"error": "الرسالة فارغة"})
            return

        if not get_gemini_key():
            self.send_json(
                HTTPStatus.OK,
                {
                    "reply": "أهلاً بك يا فندم، أنا **د / فهمان** 👋\nعشان أقدر أرد عليك بالذكاء الاصطناعي، تأكد من وضع مفتاح **GEMINI_API_KEY** في ملف `.env` ثم أعد تشغيل الخادم.",
                    "ai_status": "MISSING_GEMINI_API_KEY",
                },
            )
            return

        db_hits = search_medicines(message, limit=5)
        db_context_lines = [
            f"- {hit.get('trade_name')} ({hit.get('arabic_name')}): المادة الفعالة [{hit.get('active_ingredient')}], "
            f"السعر {hit.get('price')} ج.م, الشركة: {hit.get('company')}"
            for hit in db_hits
        ]
        sys_prompt = (
            "أنت 'د / فهمان'، المساعد الطبي والصيدلي الذكي في تطبيق Med Scan في مصر. "
            f"أجب دائماً بلغة المستخدم المختارة: {language}. إذا كانت العربية المصرية، استخدم اللهجة المصرية؛ وإلا استخدم اللغة المختارة فقط. "
            "افهم السؤال حتى لو كُتب بالعربية، لكن اكتب الرد بلغة الاختيار. حافظ على أسماء العلامات التجارية والأرقام والوحدات والجرعات. "
            "قدّم معلومات دقيقة ومختصرة، ولا تشخّص أو توصي بتغيير دواء أو جرعة. اختم بالتنبيه إلى مراجعة الطبيب أو الصيدلي. "
            "إذا أُرفقت صورة أو ملف PDF، افحص ما يظهر فيه فقط واذكر حدود وضوحه. لا تشخّص مرضاً من صورة ولا تحدد جرعة من نفسك؛ اطلب مراجعة الطبيب أو الصيدلي عند الحاجة."
        )
        if isinstance(context_drug, dict) and context_drug.get("name"):
            sys_prompt += f"\nسياق الدواء: {context_drug.get('name')}؛ المادة الفعالة: {context_drug.get('active', '')}."
        if isinstance(last_prescription, dict) and isinstance(last_prescription.get("medicines"), list):
            names = ", ".join(str(m.get("medicine_name", "")) for m in last_prescription["medicines"][:6])
            if names:
                sys_prompt += f"\nسياق الروشتة: {names}."
        if db_context_lines:
            sys_prompt += "\nبيانات قاعدة الأدوية للمساعدة في الإجابة:\n" + "\n".join(db_context_lines)

        convo_text = ""
        for item in history[-6:]:
            role = "المريض" if item.get("role") == "user" else "د / فهمان"
            convo_text += f"{role}: {item.get('text', '')}\n"
        convo_text += f"المريض: {message or 'يرجى وصف ما يمكن التعرف عليه بأمان في الصورة المرفقة.'}"
        try:
            parts: list[dict[str, Any]] = [{"text": convo_text}]
            if image_data:
                parts.append({"inlineData": {"mimeType": image_mime or "image/jpeg", "data": image_data}})
            res = call_gemini(parts, system_instruction=sys_prompt, json_mode=False)
            reply = str(res.get("text") or "").strip()
            # Always run a final language pass for non-Arabic selections. Gemini can
            # otherwise answer in the language of the prompt/history (often Arabic).
            if language not in ("Arabic (Egyptian dialect)", "Modern Standard Arabic"):
                translated = call_gemini(
                    [{"text": f"Rewrite/translate the following complete answer into {language}. The final answer MUST be entirely in {language}; do not leave Arabic sentences or explanations untranslated. Preserve medicine brand/generic names, numbers, doses, units, and medical warnings. Return only the final answer.\n\n{reply}"}],
                    system_instruction=f"You are a strict medical translator. Output ONLY in {language}. Translate every sentence, even if the source is Arabic. Do not add commentary.",
                    json_mode=False,
                )
                reply = str(translated.get("text") or "").strip() or reply
            self.send_json(HTTPStatus.OK, {"reply": reply, "ai_status": "ok"})
        except Exception as exc:
            log_server_error("handle_chat", exc)
            self.send_json(HTTPStatus.OK, {"reply": f"I couldn't get a response in {language}. Please try again.", "ai_status": "error"})

    def handle_translate_ui(self, body: dict[str, Any]) -> None:
        """Translate batches of visible app text while preserving its meaning and order."""
        lang_code = _clean_str(body.get("language"), "ar-EG")
        language = _preferred_language(lang_code)
        texts = body.get("texts")
        if not isinstance(texts, list) or len(texts) > 80:
            self.send_json(HTTPStatus.BAD_REQUEST, {"error": "Invalid translation batch"})
            return
        clean_texts = [str(text)[:400] if isinstance(text, str) else "" for text in texts]
        if language in ("Arabic (Egyptian dialect)", "Modern Standard Arabic"):
            self.send_json(HTTPStatus.OK, {"translations": clean_texts})
            return
        if not get_gemini_key():
            self.send_json(HTTPStatus.SERVICE_UNAVAILABLE, {"error": "Translation requires the configured AI service"})
            return
        prompt = (
            f"Translate each numbered app string into {language}. Return JSON only as "
            '{"translations":["..."]}, preserving the exact order and count. '
            "Translate interface labels and medical explanations faithfully. Preserve medicine brand names, all numbers, doses, units, dates, identifiers, and warning meaning. "
            "Do not add, omit, or answer anything; each output must correspond to the same input index.\n\n"
            + json.dumps(clean_texts, ensure_ascii=False)
        )
        try:
            result = call_gemini([{"text": prompt}], system_instruction=f"You are a careful UI and medical-text translator. Output only {language}.", json_mode=True)
            translated = result.get("translations") if isinstance(result, dict) else None
            if not isinstance(translated, list) or len(translated) != len(clean_texts):
                raise ValueError("Translation returned an unexpected number of strings")
            self.send_json(HTTPStatus.OK, {"translations": [str(text)[:600] for text in translated]})
        except Exception as exc:
            log_server_error("handle_translate_ui", exc)
            self.send_json(HTTPStatus.SERVICE_UNAVAILABLE, {"error": "Could not translate this screen right now"})

    def handle_places(self, body: dict[str, Any], forced_type: str | None = None) -> None:
        try:
            lat = float(body.get("lat"))
            lng = float(body.get("lng"))
        except (TypeError, ValueError):
            self.send_json(HTTPStatus.BAD_REQUEST, {"error": "إحداثيات الموقع غير صالحة"})
            return
        place_type = forced_type or _clean_str(body.get("type"), "pharmacy")
        if place_type not in ("pharmacy", "lab"):
            place_type = "pharmacy"
        language = _clean_str(body.get("language"), "ar-EG")
        items, source = fetch_nearby_places(lat, lng, place_type=place_type, language=language)
        area_name = reverse_geocode_area(lat, lng) if body.get("resolveArea") else ""
        self.send_json(
            HTTPStatus.OK,
            {
                "places": items,
                "pharmacies": items,
                "labs": items if place_type == "lab" else [],
                "type": place_type,
                "source": source,
                "lat": lat,
                "lng": lng,
                "area_name": area_name,
            },
        )

    def handle_login(self, body: dict[str, Any]) -> None:
        email = _clean_str(body.get("email")).lower()
        name = _clean_str(body.get("name"))
        provider = _clean_str(body.get("provider"), "email")
        if not email or "@" not in email:
            self.send_json(HTTPStatus.BAD_REQUEST, {"error": "يرجى إدخال بريد إلكتروني صحيح"})
            return
        db = load_users_db()
        user = db["users"].get(email)
        if not user:
            user = {
                "email": email,
                "name": name or email.split("@")[0],
                "provider": provider,
                "history": [],
                "reminders": [],
                "created_at": datetime.now().isoformat(timespec="seconds"),
            }
        elif name:
            user["name"] = name
        db["users"][email] = user
        save_users_db(db)
        self.send_json(
            HTTPStatus.OK,
            {
                "user": {"email": user["email"], "name": user["name"], "provider": user["provider"]},
                "history": user.get("history", []),
                "reminders": user.get("reminders", []),
            },
        )

    def handle_user_sync(self, body: dict[str, Any]) -> None:
        email = _clean_str(body.get("email")).lower()
        if not email:
            self.send_json(HTTPStatus.BAD_REQUEST, {"error": "البريد الإلكتروني مطلوب"})
            return
        db = load_users_db()
        user = db["users"].get(email)
        if not user:
            self.send_json(HTTPStatus.NOT_FOUND, {"error": "المستخدم غير مسجل"})
            return
        if isinstance(body.get("history"), list):
            user["history"] = body["history"][:50]
        if isinstance(body.get("reminders"), list):
            user["reminders"] = body["reminders"][:50]
        db["users"][email] = user
        save_users_db(db)
        self.send_json(HTTPStatus.OK, {"ok": True})


def main() -> None:
    port = int(os.environ.get("PORT", "8000"))
    server = ThreadingHTTPServer(("0.0.0.0", port), MidScanHandler)
    key = get_gemini_key()
    provider = get_gemini_provider(key) if key else "none"
    print(f"Mid Scan server running at http://localhost:{port}")
    print(f"Database loaded: {get_medicines_count()} medicines ({'eg_drugs.sqlite' if SQLITE_DB_FILE.exists() else 'medicines.json'})")
    print(f"Gemini API configured: {'YES (' + provider + ')' if key else 'NO (edit .env)'}")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nShutting down Mid Scan server.")
        server.server_close()


if __name__ == "__main__":
    main()
