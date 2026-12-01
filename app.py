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


# ================= مراجعة الصفحة كاملة =================
# الموبايل بيبعت صوتك مقطّع عند كل وقفة (/hear) وانت بتقرأ،
# والسيرفر يحلل كل مقطع فورًا. ولما تخلص، /review يطابق المقاطع بالآيات ويطلّع كل الأخطاء.

import threading  # noqa: E402
import time  # noqa: E402

SESS = {}
SESS_LOCK = threading.Lock()
SR = 16000
MAX_MODEL_SEC = 29


def _clean_sessions():
    now = time.time()
    with SESS_LOCK:
        for k in [k for k, v in SESS.items() if now - v["t"] > 1800]:
            del SESS[k]


def _fmt(w):
    return {
        "word": str(w.get("word", "")),
        "ok": bool(w.get("ok", True)),
        "madd": [f'{tr(m.get("name"))}: {m.get("heard", "")}' for m in w.get("madd", [])],
        "notes": [tr(n.get("msg")) for n in w.get("notes", [])],
    }


@app.post("/hear")
async def hear_segment(audio: UploadFile = File(...), sid: str = Form(...), idx: int = Form(...)):
    _clean_sessions()
    src = tempfile.NamedTemporaryFile(suffix=".audio", delete=False).name
    try:
        with open(src, "wb") as f:
            f.write(await audio.read())
        samples = to_wav16k(src)
        samples = samples[: MAX_MODEL_SEC * SR]
        h = hear(samples, riwaya="hafs")
        with SESS_LOCK:
            s = SESS.setdefault(sid, {"segs": {}, "t": time.time()})
            s["segs"][idx] = {"samples": samples, "h": h}
            s["t"] = time.time()
        return {"ok": True, "sec": round(len(samples) / SR, 1)}
    except Exception as e:
        err = "".join(traceback.format_exception(type(e), e, e.__traceback__))[-1500:]
        return JSONResponse({"error": "حصل خطأ في تحليل المقطع", "details": err}, status_code=500)
    finally:
        if os.path.exists(src):
            os.remove(src)


def _run(words, h):
    heard, probs, times = h
    ref = imam.recited(words, heard, riwaya="hafs")
    res = [_fmt(w) for w in imam.listen(
        ref, heard, heard_probs=probs, heard_times=times,
        min_prob=0.3, min_prob_jali=0.7, langs=("ar",),
    )]
    # كلمة صح = 1، صح بس عليها ملاحظة (زي زيادة كلام) = نص، غلط = صفر
    pts = sum(1 if d["ok"] and not d["notes"] else 0.5 if d["ok"] else 0 for d in res)
    return pts / max(len(words), len(res), 1), res


def _split(res, first_words):
    """يقسم نتيجة آيتين متقريين مع بعض لآيتين."""
    k = 0
    for i, d in enumerate(res):
        if k < len(first_words) and d["word"] == first_words[k]:
            k += 1
        if k == len(first_words):
            return res[: i + 1], res[i + 1:]
    n = len(first_words)
    return res[:n], res[n:]


@app.post("/review")
def review(sid: str = Form(...), page_no: int = Form(...), start: int = Form(0)):
    try:
        with SESS_LOCK:
            s = SESS.get(sid)
        if not s or not s["segs"]:
            return JSONResponse({"error": "مفيش تسجيل وصل للسيرفر"}, status_code=400)
        pg = page(page_no)
        if isinstance(pg, JSONResponse):
            return pg
        verses = pg["verses"]
        segs = [s["segs"][k] for k in sorted(s["segs"])]
        cache = {}

        def heard_of(i, j):
            if j == i:
                return segs[i]["h"]
            if (i, j) not in cache:
                cache[(i, j)] = hear(np.concatenate([segs[i]["samples"], segs[j]["samples"]]), riwaya="hafs")
            return cache[(i, j)]

        out = [None] * len(verses)
        i, p = 0, max(0, min(start, len(verses) - 1))
        while i < len(segs) and p < len(verses):
            w1 = verses[p]["words"]
            best = ("one",) + _run(w1, heard_of(i, i))
            if best[1] < 0.85:
                cands = []
                if p + 1 < len(verses):
                    w2 = w1 + verses[p + 1]["words"]
                    cands.append(("two",) + _run(w2, heard_of(i, i)))
                if i + 1 < len(segs) and (len(segs[i]["samples"]) + len(segs[i + 1]["samples"])) / SR <= MAX_MODEL_SEC:
                    cands.append(("merge",) + _run(w1, heard_of(i, i + 1)))
                if best[1] < 0.4 and p + 1 < len(verses):
                    cands.append(("skip",) + _run(verses[p + 1]["words"], heard_of(i, i)))
                for c in cands:
                    if c[1] > best[1] + 0.05:
                        best = c
            kind, score, res = best
            seg_sec = len(segs[i]["samples"]) / SR
            if score < 0.2 and seg_sec < 1.5:
                i += 1  # غالبًا كحة أو صوت جانبي
                continue
            if kind == "two":
                a, b = _split(res, w1)
                out[p], out[p + 1] = a, b
                p += 2
                i += 1
            elif kind == "skip":
                out[p + 1] = res  # الآية p اتنطّت
                p += 2
                i += 1
            elif kind == "merge":
                out[p] = res
                p += 1
                i += 2
            else:
                out[p] = res
                p += 1
                i += 1

        result, errors = [], 0
        for k, v in enumerate(verses):
            r = out[k]
            if r is None:
                result.append({"i": k, "read": False})
                continue
            errors += sum(1 for d in r if not d["ok"] or d["notes"])
            result.append({"i": k, "read": True, "words": r})
        with SESS_LOCK:
            SESS.pop(sid, None)
        return {"page": page_no, "errors": errors, "verses": result}
    except Exception as e:
        err = "".join(traceback.format_exception(type(e), e, e.__traceback__))[-1500:]
        return JSONResponse({"error": "حصل خطأ في المراجعة", "details": err}, status_code=500)
