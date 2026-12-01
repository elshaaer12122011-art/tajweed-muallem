# المعلّم - سيرفر تصحيح التجويد (نسخة Render المجانية)
# الموديل: HisnLabs/tajweed-v2 (Apache-2.0)

import json
import os
import re
import subprocess
import sys
import tempfile
import traceback
import urllib.request
import wave

import numpy as np
from fastapi import FastAPI, File, Form, UploadFile
from fastapi.responses import FileResponse, JSONResponse

APP_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_DIR = os.environ.get("MODEL_DIR", "/model")
os.chdir(MODEL_DIR)
sys.path.insert(0, MODEL_DIR)

from inference import hear  # noqa: E402  الموديل: صوت -> كتابة صوتية بأحكام التجويد
import imam  # noqa: E402               محرك الأحكام
from quran_transcript import Aya  # noqa: E402

MAX_SECONDS = 30
app = FastAPI(title="Tajweed Muallem")


def tr(d):
    if isinstance(d, dict):
        return d.get("ar") or next(iter(d.values()), "")
    return "" if d is None else str(d)


def ayah_words(sura, aya):
    return Aya(int(sura), int(aya)).get().uthmani.split(" ")


def to_wav16k(path):
    out = tempfile.NamedTemporaryFile(suffix=".wav", delete=False).name
    subprocess.run(
        ["ffmpeg", "-y", "-loglevel", "error", "-i", path,
         "-ar", "16000", "-ac", "1", "-sample_fmt", "s16", out],
        check=True,
    )
    with wave.open(out) as f:
        audio = np.frombuffer(f.readframes(f.getnframes()), "<i2").astype(np.float32) / 32768
    os.remove(out)
    return audio


@app.get("/")
def home():
    return FileResponse(os.path.join(APP_DIR, "index.html"))


VOICE_RE = re.compile(r"^v_[a-z0-9_]+\.(webm|m4a|mp3|ogg|wav|aac)$")


@app.get("/record")
def record_page():
    return FileResponse(os.path.join(APP_DIR, "record.html"))


@app.get("/v/{name}")
def voice(name: str):
    path = os.path.join(APP_DIR, name)
    if not VOICE_RE.match(name) or not os.path.isfile(path):
        return JSONResponse({"error": "not found"}, status_code=404)
    return FileResponse(path)


PAGE_CACHE = {}


def _get_json(url):
    req = urllib.request.Request(url, headers={"User-Agent": "tajweed-muallem"})
    with urllib.request.urlopen(req, timeout=15) as r:
        return json.loads(r.read().decode("utf-8"))


def page_keys(n):
    """أرقام (السورة، الآية) في صفحة المصحف رقم n (مصحف المدينة)."""
    try:
        d = _get_json(f"https://api.alquran.cloud/v1/page/{n}/quran-uthmani")
        return [(a["surah"]["number"], a["numberInSurah"]) for a in d["data"]["ayahs"]]
    except Exception:
        d = _get_json(f"https://api.quran.com/api/v4/verses/by_page/{n}?per_page=50")
        return [tuple(int(x) for x in v["verse_key"].split(":")) for v in d["verses"]]


@app.get("/page")
def page(n: int):
    if not 1 <= n <= 604:
        return JSONResponse({"error": "رقم الصفحة من 1 لـ 604"}, status_code=400)
    if n not in PAGE_CACHE:
        try:
            keys = page_keys(n)
        except Exception:
            return JSONResponse({"error": "مش قادر أجيب الصفحة دلوقتي، جرّب تاني"}, status_code=502)
        verses = []
        for s, a in keys:
            if a == 1 and s not in (1, 9):
                # البسملة قبل السورة: بتتصحح على البسملة (الفاتحة آية 1)
                verses.append({"sura": 1, "aya": 1, "basmala": True, "of": s,
                               "words": ayah_words(1, 1)})
            verses.append({"sura": s, "aya": a, "words": ayah_words(s, a)})
        PAGE_CACHE[n] = {"page": n, "verses": verses}
    return PAGE_CACHE[n]


@app.get("/health")
def health():
    return {"ok": True}


@app.get("/ayah")
def ayah(sura: int, aya: int):
    try:
        return {"words": ayah_words(sura, aya)}
    except Exception:
        return JSONResponse({"error": "رقم السورة أو الآية غير صحيح"}, status_code=400)


@app.post("/check")
async def check(audio: UploadFile = File(...), sura: int = Form(...), aya: int = Form(...)):
    src = tempfile.NamedTemporaryFile(suffix=".audio", delete=False).name
    try:
        with open(src, "wb") as f:
            f.write(await audio.read())
        words = ayah_words(sura, aya)
        samples = to_wav16k(src)
        if len(samples) / 16000 > MAX_SECONDS:
            return {"error": "التسجيل أطول من 30 ثانية، اقرأ الآية على أجزاء"}

        heard, probs, times = hear(samples, riwaya="hafs")
        ref = imam.recited(words, heard, riwaya="hafs")
        results = imam.listen(
            ref, heard, heard_probs=probs, heard_times=times,
            min_prob=0.3, min_prob_jali=0.7, langs=("ar",),
        )

        data, spoken = [], []
        for w in results:
            word = str(w.get("word", ""))
            ok = bool(w.get("ok", True))
            madd = [f'{tr(m.get("name"))}: {m.get("heard", "")}' for m in w.get("madd", [])]
            notes = [tr(n.get("msg")) for n in w.get("notes", [])]
            raw = json.loads(json.dumps(w, default=str, ensure_ascii=False))
            data.append({"word": word, "ok": ok, "madd": madd, "notes": notes, "raw": raw})
            if not ok or notes:
                spoken.append(f"في كلمة {word}: " + "، ".join(notes or madd or ["راجع النطق"]))

        wrong = sum(1 for d in data if not d["ok"])
        tajweed = sum(1 for d in data if d["ok"] and d["notes"])
        if wrong == 0 and tajweed == 0:
            say = "أحسنت، القراءة صحيحة."
        else:
            say = "أعد الآية. " + ". ".join(spoken)
        return {"sura": sura, "aya": aya, "ok": wrong == 0 and tajweed == 0,
                "wrong": wrong, "tajweed": tajweed,
                "words": data, "say": say, "heard": str(heard)}
    except Exception as e:
        err = "".join(traceback.format_exception(type(e), e, e.__traceback__))[-1500:]
        return JSONResponse({"error": "حصل خطأ في السيرفر", "details": err}, status_code=500)
    finally:
        if os.path.exists(src):
            os.remove(src)
