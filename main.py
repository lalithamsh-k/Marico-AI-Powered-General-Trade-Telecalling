"""
main.py - Voice front-end for the telecalling agent.

    browser mic -> Sarvam STT (Saaras) -> llm.py (Gemini + tools.py)
                -> Sarvam TTS (Bulbul)  -> browser speaker

Run from the folder that contains data/ and static/:
    uvicorn main:app --port 8000
Then open http://localhost:8000
"""
import asyncio
import json
import math
import os
import re
import time
from collections import Counter, defaultdict
from contextlib import asynccontextmanager
from datetime import datetime
from pathlib import Path
from typing import Optional

import httpx
from dotenv import load_dotenv

load_dotenv()  # must run before `import llm` (llm reads GEMINI_FALLBACK_MODEL at import time)

from fastapi import FastAPI, File, Form, UploadFile
from fastapi.responses import FileResponse, JSONResponse
from pydantic import BaseModel

import llm
import tools

# =========================================================
# 1. CONFIG
# =========================================================

SARVAM_API_KEY = os.getenv("SARVAM_API_KEY", "")
SARVAM_BASE = "https://api.sarvam.ai"
STT_MODEL = os.getenv("SARVAM_STT_MODEL", "saaras:v4")
TTS_MODEL = os.getenv("SARVAM_TTS_MODEL", "bulbul:v3")
TTS_SPEAKER = os.getenv("SARVAM_TTS_SPEAKER", "shubh")  # must be a speaker of TTS_MODEL
TTS_CODEC = os.getenv("SARVAM_TTS_CODEC", "mp3")
TTS_PACE = float(os.getenv("SARVAM_TTS_PACE", "1.0"))
# Bulbul has no Assamese voice. Set e.g. "bn-IN" to read Assamese replies with a
# Bengali voice (pronunciation will be off). Empty = show text only.
ASSAMESE_TTS_FALLBACK = os.getenv("ASSAMESE_TTS_FALLBACK", "")

AUDIO_MIME = {"mp3": "audio/mpeg", "wav": "audio/wav", "aac": "audio/aac", "flac": "audio/flac"}
INDEX_HTML = Path(__file__).parent / "static" / "index.html"

# key -> STT language/mode and TTS language (None = Sarvam has no voice)
def _lang(name, native, code, mode="transcribe", tts="same"):
    return dict(name=name, native=native, stt=code, mode=mode,
                tts=code if tts == "same" else tts)

LANGS = {
    "hi-IN": _lang("Hindi", "हिन्दी", "hi-IN"),
    "hinglish": _lang("Hinglish", "Hinglish", "hi-IN", mode="codemix"),
    "te-IN": _lang("Telugu", "తెలుగు", "te-IN"),
    "ta-IN": _lang("Tamil", "தமிழ்", "ta-IN"),
    "ml-IN": _lang("Malayalam", "മലയാളം", "ml-IN"),
    "od-IN": _lang("Odia", "ଓଡ଼ିଆ", "od-IN"),
    "mr-IN": _lang("Marathi", "मराठी", "mr-IN"),
    "as-IN": _lang("Assamese", "অসমীয়া", "as-IN", tts=None),
    "kn-IN": _lang("Kannada", "ಕನ್ನಡ", "kn-IN"),
    "bn-IN": _lang("Bengali", "বাংলা", "bn-IN"),
    "gu-IN": _lang("Gujarati", "ગુજરાતી", "gu-IN"),
    "pa-IN": _lang("Punjabi", "ਪੰਜਾਬੀ", "pa-IN"),
    "en-IN": _lang("English", "English", "en-IN"),
}

# Retailer CSV "Preferred_Language" text -> LANGS key
PROFILE_NAMES = {
    "hinglish": "hinglish", "hindi": "hi-IN", "telugu": "te-IN", "tamil": "ta-IN",
    "malayalam": "ml-IN", "odia": "od-IN", "oriya": "od-IN", "marathi": "mr-IN",
    "assamese": "as-IN", "asomiya": "as-IN", "kannada": "kn-IN", "bengali": "bn-IN",
    "bangla": "bn-IN", "gujarati": "gu-IN", "punjabi": "pa-IN", "english": "en-IN",
}


def profile_language_key(value) -> Optional[str]:
    v = str(value or "").strip().lower()
    if v in {k.lower() for k in LANGS}:
        return next(k for k in LANGS if k.lower() == v)
    for name, key in PROFILE_NAMES.items():
        if name in v:
            return key
    return None


# =========================================================
# 2. SCRIPT -> LANGUAGE (which voice should read the reply)
# =========================================================

SCRIPTS = [
    ("deva", 0x0900, 0x097F), ("beng", 0x0980, 0x09FF), ("guru", 0x0A00, 0x0A7F),
    ("gujr", 0x0A80, 0x0AFF), ("orya", 0x0B00, 0x0B7F), ("taml", 0x0B80, 0x0BFF),
    ("telu", 0x0C00, 0x0C7F), ("knda", 0x0C80, 0x0CFF), ("mlym", 0x0D00, 0x0D7F),
]
SCRIPT_LANG = {"guru": "pa-IN", "gujr": "gu-IN", "orya": "od-IN", "taml": "ta-IN",
               "telu": "te-IN", "knda": "kn-IN", "mlym": "ml-IN"}
HINGLISH_WORDS = {
    "hai", "hain", "aap", "aapka", "aapke", "apka", "apke", "kya", "nahi", "nahin",
    "haan", "chahiye", "karo", "kijiye", "kitna", "kitne", "abhi", "bhi", "mujhe",
    "humare", "thoda", "bilkul", "theek", "accha", "achha", "dena", "lena", "bhej",
}


def reply_language(text: str, hint: Optional[str]) -> str:
    """Pick the LANGS key for a piece of text. `hint` (the call's current
    language) breaks ties Devanagari = Hindi/Marathi and Bengali = Bengali/Assamese."""
    counts, latin = Counter(), 0
    for ch in text:
        cp = ord(ch)
        if cp < 128:
            latin += ch.isalpha()
            continue
        for name, lo, hi in SCRIPTS:
            if lo <= cp <= hi:
                counts[name] += 1
                break
    indic = sum(counts.values())
    if indic and indic >= 0.4 * latin:
        script = counts.most_common(1)[0][0]
        if script == "deva":
            if hint == "mr-IN" or ("ळ" in text and hint not in ("hi-IN", "hinglish")):
                return "mr-IN"
            return "hi-IN"
        if script == "beng":
            if hint == "as-IN" or "ৰ" in text or "ৱ" in text:  # letters unique to Assamese
                return "as-IN"
            return "bn-IN"
        return SCRIPT_LANG[script]
    # Latin script: English, or romanized Hinglish
    words = re.findall(r"[a-z]+", text.lower())
    if hint == "hinglish" or sum(w in HINGLISH_WORDS for w in words) >= 2:
        return "hinglish"
    return "en-IN"


# =========================================================
# 3. SARVAM CLIENTS
# =========================================================

http: httpx.AsyncClient = None  # created in lifespan


class SarvamError(Exception):
    pass


def _sarvam_error(resp: httpx.Response) -> str:
    try:
        body = resp.json()
        msg = (body.get("error") or {}).get("message") or str(body)
    except Exception:
        msg = resp.text[:300]
    return f"Sarvam {resp.status_code}: {msg}"


def _need_key():
    if not SARVAM_API_KEY:
        raise SarvamError("SARVAM_API_KEY is not set in .env")


async def sarvam_stt(audio: bytes, content_type: str, lang_key: str) -> dict:
    """Transcribe one recorded turn (Sarvam REST limit: 30 s)."""
    _need_key()
    base_type = (content_type or "audio/webm").split(";")[0].strip()
    ext = {"audio/mp4": "mp4", "audio/ogg": "ogg", "audio/wav": "wav"}.get(base_type, "webm")
    cfg = LANGS.get(lang_key)
    data = {
        "model": STT_MODEL,
        "mode": cfg["mode"] if cfg else "transcribe",
        "language_code": cfg["stt"] if cfg else "unknown",  # unknown = auto-detect
    }
    r = await http.post(
        f"{SARVAM_BASE}/speech-to-text",
        headers={"api-subscription-key": SARVAM_API_KEY},
        files={"file": (f"turn.{ext}", audio, base_type)},
        data=data,
    )
    if r.status_code != 200:
        raise SarvamError(_sarvam_error(r))
    body = r.json()
    code = body.get("language_code")
    return {"transcript": (body.get("transcript") or "").strip(),
            "language": code if code in LANGS else None}


def speakable(text: str) -> str:
    """Strip markdown/emoji that TTS would read aloud or choke on."""
    text = re.sub(r"[*_`#>]+", "", text)
    text = re.sub(r"^\s*[-\u2022]\s+", "", text, flags=re.M)
    text = re.sub(r"[\U0001F300-\U0001FAFF\u2600-\u27BF]", "", text)
    return re.sub(r"\s+", " ", text).strip()


def split_text(text: str, limit: int = 2000) -> list:
    if len(text) <= limit:
        return [text]
    parts, cur = [], ""
    for s in re.split(r"(?<=[.!?\u0964\u0965])\s+", text):
        if cur and len(cur) + len(s) + 1 > limit:
            parts.append(cur)
            cur = ""
        cur = f"{cur} {s}".strip()
    return parts + ([cur] if cur else [])


async def sarvam_tts(text: str, lang_code: str) -> list:
    """Returns a list of base64 audio segments (usually one)."""
    _need_key()
    out = []
    for chunk in split_text(speakable(text)):
        if not chunk:
            continue
        r = await http.post(
            f"{SARVAM_BASE}/text-to-speech",
            headers={"api-subscription-key": SARVAM_API_KEY},
            json={
                "text": chunk,
                "language_code": lang_code,
                "model": TTS_MODEL,
                "speaker": TTS_SPEAKER,
                "pace": TTS_PACE,
                "output_audio_codec": TTS_CODEC,
                "enable_preprocessing": True,  # reads numbers / English words properly
            },
        )
        if r.status_code != 200:
            raise SarvamError(_sarvam_error(r))
        out.extend(r.json().get("audios", []))
    return out


# =========================================================
# 4. HOOKS INTO llm.py (no edits to llm.py needed)
# =========================================================

# 4a. Tool-call trace, shown in the "Tools" tab
TRACE = defaultdict(list)
_orig_execute_tool = llm.execute_tool


def to_jsonable(o):
    """numpy/pandas -> plain JSON; NaN -> None (browsers reject NaN)."""
    if o is None or isinstance(o, (str, bool)):
        return o
    if isinstance(o, float):
        return o if math.isfinite(o) else None
    if isinstance(o, int):
        return o
    if isinstance(o, dict):
        return {str(k): to_jsonable(v) for k, v in o.items()}
    if isinstance(o, (list, tuple, set)):
        return [to_jsonable(v) for v in o]
    if hasattr(o, "item"):
        try:
            return to_jsonable(o.item())
        except Exception:
            pass
    return str(o)


def _shrink(result):
    text = json.dumps(result, ensure_ascii=False)
    if len(text) > 5000:
        return {"_truncated": True, "preview": text[:1500]}
    return result


def _traced_execute_tool(retailer_id, tool_name, arguments, session):
    t0 = time.perf_counter()
    entry = {"tool": tool_name, "args": to_jsonable(arguments)}
    try:
        result = _orig_execute_tool(retailer_id=retailer_id, tool_name=tool_name,
                                    arguments=arguments, session=session)
        entry["result"] = _shrink(to_jsonable(result))
        return result
    except Exception as e:
        entry["result"] = {"success": False, "reason": str(e)}
        raise
    finally:
        entry["ms"] = int((time.perf_counter() - t0) * 1000)
        TRACE[str(retailer_id)].append(entry)


llm.execute_tool = _traced_execute_tool

# 4b. Confirmation gate that works for spoken, multilingual replies.
# llm.chat() clears `awaiting_confirmation` unless the reply exactly matches a short
# English/Hindi phrase list, so "haan bilkul" or "అవును" would make confirm_order
# fail. This is a best-effort replacement; the LLM still decides when to call
# confirm_order, this only checks the reply sounds like a yes and not a no.
_AFFIRM = set("""
yes yeah yep yup ok okay sure confirm confirmed proceed
haan han haa haanji bilkul theek thik sahi karo kardo kijiye pakka
हाँ हां हाँजी बिल्कुल ठीक सही करो कीजिए पक्का हो होय करा बरोबर
అవును సరే చేయండి ఓకే చేయి avunu sare
ஆம் ஆமாம் சரி செய்யுங்கள் aam sari
അതെ ശരി ഓക്കേ ചെയ്യൂ ചെയ്യുക
ಹೌದು ಸರಿ ಮಾಡಿ ಓಕೆ houdu
হ্যাঁ হাঁ ঠিক করুন করো হয় কৰক কৰা
હા બરાબર ચોક્કસ કરો
ହଁ ଠିକ୍ ଠିକ କରନ୍ତୁ
ਹਾਂ ਠੀਕ ਕਰੋ
""".split())
_NEGATE = set("""
no nope not dont don't cancel stop wait nahi nahin mat ruko
नहीं नही ना नको नाही मत रुको रद्द
వద్దు కాదు లేదు ఆగండి
இல்லை வேண்டாம் வேண்டா
ഇല്ല വേണ്ട
ಇಲ್ಲ ಬೇಡ
না নাই থাক নহয় নালাগে
ના નહીં નહિ
ନା ନାହିଁ
ਨਹੀਂ ਨਾ
""".split())


def voice_friendly_confirmation(text) -> bool:
    words = [w for w in re.split(r"[\s,.;:!?\u0964\u0965\"'()\-\u2013\u2014\u2026]+",
                                 str(text).strip().lower()) if w]
    if not words or len(words) > 12:
        return False
    if any(w in _NEGATE for w in words):
        return False
    return any(w in _AFFIRM for w in words)


llm.is_explicit_confirmation = voice_friendly_confirmation

# =========================================================
# 5. CALL STATE + SHARED TURN LOGIC
# =========================================================

CALLS = {}  # retailer_id -> {"setting": "auto" | LANGS key, "hint": LANGS key | None}


def order_snapshot(rid: str) -> dict:
    items = list(tools.pending_orders.get(str(rid), {}).values())
    total = round(sum(i["Quantity"] * i["Billing_Price"] for i in items), 2)
    return {"items": items, "total_value": total}


def _run(fn, *args):
    try:
        return fn(*args)
    except Exception as e:  # Gemini 4xx/5xx, network, etc.
        return {"success": False, "reason": f"{type(e).__name__}: {e}"}


async def speak(rid: str, text: str) -> dict:
    call = CALLS[rid]
    key = reply_language(text, call["hint"])
    cfg = LANGS[key]
    code, note = cfg["tts"], None
    if not code:
        if ASSAMESE_TTS_FALLBACK and key == "as-IN":
            code = ASSAMESE_TTS_FALLBACK
            note = f"Sarvam has no Assamese voice; read with {code}."
        else:
            return {"available": False, "language": key, "language_name": cfg["name"],
                    "note": f"Sarvam Bulbul has no {cfg['name']} voice, so this reply is text only."}
    t0 = time.perf_counter()
    try:
        segments = await sarvam_tts(text, code)
    except Exception as e:
        return {"available": False, "language": key, "language_name": cfg["name"],
                "note": f"Voice failed: {e}"}
    return {"available": bool(segments), "language": key, "language_name": cfg["name"],
            "segments": segments, "mime": AUDIO_MIME.get(TTS_CODEC, "audio/mpeg"),
            "ms": int((time.perf_counter() - t0) * 1000), "note": note}


def ok(payload: dict):
    return JSONResponse(to_jsonable(payload))


def fail(reason: str, **extra):
    return ok({"success": False, "reason": reason, **extra})


async def agent_turn(rid: str, text: str, extra: Optional[dict] = None):
    t0 = time.perf_counter()
    TRACE[rid] = []
    result = await asyncio.to_thread(_run, llm.chat, rid, text)
    llm_ms = int((time.perf_counter() - t0) * 1000)
    trace = TRACE.pop(rid, [])
    if not result.get("success"):
        return fail(result.get("reason", "LLM failed"), trace=trace, **(extra or {}))
    reply = result["response"]
    tts = await speak(rid, reply)
    placed = next((t["result"] for t in trace
                   if t["tool"] == "confirm_order"
                   and isinstance(t.get("result"), dict) and t["result"].get("success")), None)
    return ok({"success": True, "reply": reply, "tts": tts, "trace": trace,
               "pending_order": order_snapshot(rid), "order_placed": placed,
               "ms": {"llm": llm_ms, "tts": tts.get("ms"), **((extra or {}).pop("ms", {}))},
               **(extra or {})})


# =========================================================
# 6. API
# =========================================================

@asynccontextmanager
async def lifespan(app):
    global http
    http = httpx.AsyncClient(timeout=httpx.Timeout(60.0, connect=10.0))
    if not SARVAM_API_KEY:
        print("WARNING: SARVAM_API_KEY is not set; speech will not work.")
    yield
    await http.aclose()


app = FastAPI(lifespan=lifespan)


@app.get("/")
def index():
    return FileResponse(INDEX_HTML, headers={"Cache-Control": "no-cache"})


@app.get("/api/config")
def config():
    return ok({
        "languages": [{"key": k, "name": v["name"], "native": v["native"], "voice": bool(v["tts"])}
                      for k, v in LANGS.items()],
        "sarvam_key": bool(SARVAM_API_KEY), "stt_model": STT_MODEL,
        "tts_model": TTS_MODEL, "tts_speaker": TTS_SPEAKER,
        "assamese_fallback": ASSAMESE_TTS_FALLBACK or None,
    })


@app.get("/api/retailers")
def list_retailers():
    now = datetime.now()
    rows = []
    for _, r in tools.retailers.iterrows():
        window = r.get("Preferred_Calling_Window")
        rows.append({
            "id": str(r["Retailer_ID"]), "name": r.get("Retailer_Name"),
            "language": r.get("Preferred_Language"),
            "language_key": profile_language_key(r.get("Preferred_Language")),
            "window": window, "in_window": tools.is_within_calling_window(window, now),
            "dnc": tools.is_do_not_call(r),
        })
    return ok({"retailers": rows, "server_time": now.strftime("%H:%M")})


STOCK_COLS = ["SKU_ID", "Product_Name", "Brand", "Pack_Size", "Est_Retailer_Stock",
              "Days_of_Stock_Left", "Average_Monthly_Quantity_Units",
              "Last_Order_Quantity_Units", "Days_Since_Last_Order"]


@app.get("/api/retailers/{rid}/context")
def retailer_context(rid: str):
    ctx = tools.get_retailer_context(rid)
    if "error" in ctx:
        return JSONResponse({"error": ctx["error"]}, status_code=404)
    skus = tools.fact[tools.fact["Retailer_ID"].astype(str) == str(rid)]
    cols = [c for c in STOCK_COLS if c in skus.columns] or list(skus.columns)[:8]
    return ok({
        "retailer": ctx["retailer"],
        "low_stock": ctx["low_stock_products"],
        "stock": skus[cols].to_dict(orient="records"),
        "recommendations": tools.get_recommendations(rid, 6),
        "do_not_call": ctx["do_not_call"],
        "in_window": tools.is_within_calling_window(
            ctx["retailer"].get("Preferred_Calling_Window"), datetime.now()),
    })


class StartReq(BaseModel):
    retailer_id: str
    language: str = "auto"


class TextReq(BaseModel):
    retailer_id: str
    text: str


class EndReq(BaseModel):
    retailer_id: str


@app.post("/api/call/start")
async def call_start(req: StartReq):
    rid = req.retailer_id
    tools.pending_orders.pop(rid, None)  # every demo call starts with an empty order
    TRACE[rid] = []
    t0 = time.perf_counter()
    result = await asyncio.to_thread(_run, llm.start_session, rid)
    if not result.get("success"):
        return fail(result.get("reason", "Could not start the call"))
    llm_ms = int((time.perf_counter() - t0) * 1000)
    row = tools.get_row(tools.retailers, "Retailer_ID", rid)
    profile = profile_language_key(row.get("Preferred_Language")) if row is not None else None
    setting = req.language if req.language in LANGS else "auto"
    CALLS[rid] = {"setting": setting, "hint": profile if setting == "auto" else setting}
    tts = await speak(rid, result["response"])
    return ok({"success": True, "reply": result["response"], "tts": tts,
               "trace": TRACE.pop(rid, []), "pending_order": order_snapshot(rid),
               "ms": {"llm": llm_ms, "tts": tts.get("ms")}})


def _update_hint(call: dict, detected: Optional[str], text: str):
    if call["setting"] != "auto":
        call["hint"] = call["setting"]
    elif detected:
        call["hint"] = detected
    else:
        call["hint"] = reply_language(text, call["hint"])


@app.post("/api/call/turn")
async def call_turn(retailer_id: str = Form(...), audio: UploadFile = File(...)):
    call = CALLS.get(retailer_id)
    if not call:
        return fail("No active call. Start the call first.")
    raw = await audio.read()
    if len(raw) < 1500:
        return ok({"success": True, "empty": True})
    t0 = time.perf_counter()
    try:
        heard = await sarvam_stt(raw, audio.content_type, call["setting"])
    except Exception as e:
        return fail(f"Speech recognition failed: {e}")
    stt_ms = int((time.perf_counter() - t0) * 1000)
    if not heard["transcript"]:
        return ok({"success": True, "empty": True})
    _update_hint(call, heard["language"], heard["transcript"])
    return await agent_turn(retailer_id, heard["transcript"], {
        "transcript": heard["transcript"],
        "detected_language": heard["language"],
        "ms": {"stt": stt_ms},
    })


@app.post("/api/call/text")
async def call_text(req: TextReq):
    call = CALLS.get(req.retailer_id)
    if not call:
        return fail("No active call. Start the call first.")
    text = req.text.strip()
    if not text:
        return ok({"success": True, "empty": True})
    _update_hint(call, None, text)
    return await agent_turn(req.retailer_id, text, {"transcript": text})


@app.post("/api/call/end")
def call_end(req: EndReq):
    CALLS.pop(req.retailer_id, None)
    return ok(llm.end_session(req.retailer_id))


if __name__ == "__main__":
    import uvicorn
    uvicorn.run("main:app", host="127.0.0.1", port=8000)