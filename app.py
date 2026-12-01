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
from fastapi.responses import FileResponse, JSONResponse, Response

APP_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_DIR = os.environ.get("MODEL_DIR", "/model")
os.chdir(MODEL_DIR)
sys.path.insert(0, MODEL_DIR)

from inference import hear  # noqa: E402  الموديل: صوت -> كتابة صوتية بأحكام التجويد
import imam  # noqa: E402               محرك الأحكام
from quran_transcript import Aya  # noqa: E402

MAX_SECONDS = 30
# أقل درجة ثقة علشان المحرك يقول "غلطة" (الافتراضي 0.3 / 0.7 كان حساس زيادة على أصوات حقيقية)
MIN_PROB = 0.5
MIN_PROB_JALI = 0.85
app = FastAPI(title="Tajweed Muallem")


@app.middleware("http")
async def _isolation_headers(request, call_next):
    # لازمين علشان المتصفح يسمح للموديل يشتغل على كذا معالج في نفس الوقت
    resp = await call_next(request)
    resp.headers["Cross-Origin-Opener-Policy"] = "same-origin"
    resp.headers["Cross-Origin-Embedder-Policy"] = "credentialless"
    return resp


@app.head("/")
def home_head():
    return Response(status_code=200)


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
            min_prob=MIN_PROB, min_prob_jali=MIN_PROB_JALI, langs=("ar",),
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
# - الموبايل بيقطّع صوتك عند الوقفات، ويشغّل الموديل بنفسه (onnxruntime-web).
# - السيرفر بيجهّز مدخلات الموديل (/prep) ويفك مخرجاته ويطبّق أحكام التجويد (/fin).
# - المطابقة بين المقاطع والآيات بتحصل أول بأول وانت بتقرأ، و/review بيقفلها.
# - لو الموبايل ماقدرش يشغّل الموديل، /hear بيشغّله على السيرفر.

import io  # noqa: E402
import threading  # noqa: E402
import time  # noqa: E402
import uuid  # noqa: E402

import onnxruntime as ort  # noqa: E402
from fastapi import Request  # noqa: E402
from fastapi.responses import Response  # noqa: E402

SR = 16000
MAX_MODEL_SEC = 29
SESS = {}
SESS_LOCK = threading.Lock()
PREP = {}  # token -> {"samples", "names", "t"}

# ---------- اعتراض onnxruntime: نجيب المدخلات ونحقن المخرجات ----------
_TL = threading.local()
_ORIG_RUN = ort.InferenceSession.run
MODEL_INFO = {"path": None}


class _Captured(BaseException):  # BaseException علشان مايتمسكش جوه كود الموديل
    def __init__(self, feeds, names):
        self.feeds, self.names = feeds, names


def _patched_run(self, output_names, input_feed, run_options=None):
    mode = getattr(_TL, "mode", None)
    if MODEL_INFO["path"] is None:
        MODEL_INFO["path"] = getattr(self, "_model_path", None)
    names = list(output_names) if output_names else [o.name for o in self.get_outputs()]
    if mode == "capture":
        raise _Captured({k: np.asarray(v) for k, v in input_feed.items()}, names)
    if mode == "inject" and getattr(_TL, "outputs", None) is not None:
        outs = _TL.outputs
        _TL.outputs = None
        return [outs[n] for n in names]
    return _ORIG_RUN(self, output_names, input_feed, run_options)


ort.InferenceSession.run = _patched_run


def _model_path():
    if MODEL_INFO["path"] is None:
        try:
            hear(np.zeros(SR, dtype=np.float32), riwaya="hafs")
        except Exception:
            pass
    p = MODEL_INFO["path"]
    if p and not os.path.isabs(p):
        p = os.path.join(MODEL_DIR, p)
    if not p or not os.path.isfile(p):
        cands = sorted(
            [os.path.join(MODEL_DIR, "onnx", f) for f in os.listdir(os.path.join(MODEL_DIR, "onnx"))
             if f.endswith(".onnx")],
            key=lambda f: ("int8" not in f, f))
        p = cands[0] if cands else None
    return p


@app.get("/model.onnx")
def model_file(variant: str = "auto"):
    p = _model_path()
    if variant == "fp32":
        # نسخة الموديل الكاملة (عمليات عادية تشتغل في أي متصفح)
        d = os.path.join(MODEL_DIR, "onnx")
        full = [os.path.join(d, f) for f in os.listdir(d) if f.endswith(".onnx") and "int8" not in f and "quant" not in f]
        if full:
            p = max(full, key=os.path.getsize)
    if not p:
        return JSONResponse({"error": "model not found"}, status_code=404)
    return FileResponse(p, media_type="application/octet-stream",
                        headers={"Cache-Control": "public, max-age=31536000"})


# ---------- قراءة الصوت ----------
def read_wav_bytes(data):
    """الموبايل بيبعت WAV جاهز 16k mono، فبنقراه على طول من غير ffmpeg."""
    try:
        with wave.open(io.BytesIO(data)) as f:
            if f.getframerate() == SR and f.getnchannels() == 1 and f.getsampwidth() == 2:
                return np.frombuffer(f.readframes(f.getnframes()), "<i2").astype(np.float32) / 32768
    except Exception:
        pass
    src = tempfile.NamedTemporaryFile(suffix=".audio", delete=False).name
    try:
        with open(src, "wb") as f:
            f.write(data)
        return to_wav16k(src)
    finally:
        os.remove(src)


# ---------- تغليف التنسورات (binary) ----------
def pack(header, arrays):
    blobs, metas, off = [], [], 0
    for name, a in arrays:
        orig = str(a.dtype)
        if a.dtype == np.float32 or a.dtype == np.float64:
            b = a.astype(np.float16).tobytes(); dt = "float16"; orig = "float32"
        elif a.dtype == np.int64:
            b = a.astype(np.int32).tobytes(); dt = "int32"
        else:
            b = a.tobytes(); dt = str(a.dtype)
        metas.append({"name": name, "dtype": dt, "orig": orig, "shape": list(a.shape), "offset": off, "bytes": len(b)})
        blobs.append(b); off += len(b)
    header = dict(header, tensors=metas)
    hb = json.dumps(header).encode("utf-8")
    return len(hb).to_bytes(4, "little") + hb + b"".join(blobs)


def unpack(meta, raw):
    out = {}
    for m in meta:
        b = raw[m["offset"]: m["offset"] + m["bytes"]]
        a = np.frombuffer(b, dtype=np.dtype(m["dtype"])).reshape(m["shape"])
        if m.get("orig") and m["orig"] != m["dtype"]:
            a = a.astype(np.dtype(m["orig"]))
        out[m["name"]] = a
    return out


# ---------- الجلسات ----------
def _clean():
    now = time.time()
    with SESS_LOCK:
        for k in [k for k, v in SESS.items() if now - v["t"] > 1800]:
            del SESS[k]
        for k in [k for k, v in PREP.items() if now - v["t"] > 600]:
            del PREP[k]


def _sess(sid):
    with SESS_LOCK:
        s = SESS.get(sid)
        if s:
            s["t"] = time.time()
        return s


@app.post("/begin")
def begin(sid: str = Form(...), page_no: int = Form(...), start: int = Form(0)):
    _clean()
    pg = page(page_no)
    if isinstance(pg, JSONResponse):
        return pg
    n = len(pg["verses"])
    with SESS_LOCK:
        SESS[sid] = {"t": time.time(), "page_no": page_no, "verses": pg["verses"],
                     "samples": {}, "segs": {}, "pairs": {}, "pending_pairs": set(),
                     "i": 0, "p": max(0, min(start, n - 1)), "out": {}, "lock": threading.Lock(),
                     "stats": {"server_ms": 0, "segs": 0}}
    return {"ok": True, "verses": n}


def _samples_for(s, kind, i, j):
    if kind == "pair":
        return np.concatenate([s["samples"][i], s["samples"][j]])
    return s["samples"][i]


# ---------- 1) تجهيز مدخلات الموديل ----------
@app.post("/prep")
async def prep(request: Request):
    t0 = time.time()
    form = await request.form()
    sid, kind = form["sid"], form.get("kind", "seg")
    i, j = int(form.get("i", 0)), int(form.get("j", -1))
    s = _sess(sid)
    if not s:
        return JSONResponse({"error": "الجلسة انتهت، ابدأ تاني"}, status_code=400)
    if kind == "seg":
        data = await form["audio"].read()
        smp = read_wav_bytes(data)[: MAX_MODEL_SEC * SR]
        s["samples"][i] = smp
    smp = _samples_for(s, kind, i, j)
    _TL.mode = "capture"
    try:
        hear(smp, riwaya="hafs")
        return JSONResponse({"error": "capture failed"}, status_code=500)
    except _Captured as c:
        token = uuid.uuid4().hex
        PREP[token] = {"sid": sid, "kind": kind, "i": i, "j": j, "names": c.names, "t": time.time()}
        body = pack({"token": token, "outputs": c.names, "ms": int((time.time() - t0) * 1000)},
                    list(c.feeds.items()))
        return Response(body, media_type="application/octet-stream")
    except Exception as e:
        err = "".join(traceback.format_exception(type(e), e, e.__traceback__))[-1500:]
        return JSONResponse({"error": "prep failed", "details": err}, status_code=500)
    finally:
        _TL.mode = None


def _store(s, kind, i, j, h):
    with s["lock"]:
        if kind == "pair":
            s["pairs"][(i, j)] = h
            s["pending_pairs"].discard((i, j))
        else:
            s["segs"][i] = h
        try:
            _step(s, final=False)
        except Exception:
            traceback.print_exc()  # المقطع اتخزّن؛ المطابقة هتكمّل في المراجعة


# ---------- 2) فك مخرجات الموديل اللي اتشغّل على الموبايل ----------
@app.post("/fin")
async def fin(request: Request):
    t0 = time.time()
    form = await request.form()
    token = form["token"]
    dry = form.get("dry") == "1"
    job = PREP.get(token) if dry else PREP.pop(token, None)
    if not job:
        return JSONResponse({"error": "token expired"}, status_code=400)
    s = _sess(job["sid"])
    if not s:
        return JSONResponse({"error": "الجلسة انتهت"}, status_code=400)
    try:
        meta = json.loads(form["meta"])
        raw = await form["data"].read()
        outs = unpack(meta, raw)
        smp = _samples_for(s, job["kind"], job["i"], job["j"])
        _TL.mode, _TL.outputs = "inject", outs
        h = hear(smp, riwaya="hafs")
    except Exception as e:
        err = "".join(traceback.format_exception(type(e), e, e.__traceback__))[-1500:]
        return JSONResponse({"error": "fin failed", "details": err}, status_code=500)
    finally:
        _TL.mode, _TL.outputs = None, None
    if dry:
        # اختبار ذاتي: نرجّع اللي الموبايل سمعه من غير ما نخزّنه
        return {"ok": True, "ms": int((time.time() - t0) * 1000), "sk": skel(h[0])}
    _store(s, job["kind"], job["i"], job["j"], h)
    ms = int((time.time() - t0) * 1000)
    s["stats"]["server_ms"] += ms
    return {"ok": True, "ms": ms, "aligned": s["p"], "sk": skel(h[0])}


# ---------- احتياطي: الموديل على السيرفر ----------
@app.post("/hear")
async def hear_segment(request: Request):
    t0 = time.time()
    form = await request.form()
    sid, kind = form["sid"], form.get("kind", "seg")
    i, j = int(form.get("i", 0)), int(form.get("j", -1))
    s = _sess(sid)
    if not s:
        return JSONResponse({"error": "الجلسة انتهت، ابدأ تاني"}, status_code=400)
    try:
        if kind == "seg" and "audio" in form:
            smp = read_wav_bytes(await form["audio"].read())[: MAX_MODEL_SEC * SR]
            s["samples"][i] = smp
        h = hear(_samples_for(s, kind, i, j), riwaya="hafs")
    except Exception as e:
        err = "".join(traceback.format_exception(type(e), e, e.__traceback__))[-1500:]
        return JSONResponse({"error": "حصل خطأ في تحليل المقطع", "details": err}, status_code=500)
    if form.get("probe") == "1":
        # اختبار ذاتي: نرجّع اللي السيرفر سمعه من غير ما نخزّنه
        return {"ok": True, "ms": int((time.time() - t0) * 1000), "sk": skel(h[0])}
    _store(s, kind, i, j, h)
    ms = int((time.time() - t0) * 1000)
    s["stats"]["server_ms"] += ms
    return {"ok": True, "ms": ms, "aligned": s["p"]}


# ---------- 3) المطابقة بين المقاطع والآيات ----------
_EXTRA_RE = re.compile(r"^\s*زيادة\s*[:：]\s*(.+?)\s*$")
_DROP_RE = re.compile(r"^\s*سقط(?:\s*(?:حرف|حروف|كلمة|كلمات))?\s*[:：]\s*(.+?)\s*$")
_SOFT_ONSET = set("ءأإآاٱ")
_HARAKAT = re.compile(r"[ً-ْٰ۟-ۭـ]")


def _glottal_fix(res):
    """"زيادة: ء" لوحدها غالبًا وقفة حنجرة طبيعية بين الحروف، مش غلطة في القراءة."""
    out = []
    for d in res:
        keep = []
        for n in d["notes"]:
            m = _EXTRA_RE.match(n)
            if m and _HARAKAT.sub("", m.group(1)).replace(" ", "") in ("ء", "ا", "أ", "إ"):
                continue
            keep.append(n)
        if len(keep) != len(d["notes"]):
            d = dict(d, notes=keep)
            if not keep and not d["ok"] and not d["madd"]:
                d["ok"] = True
        out.append(d)
    return out


def _onset_fix(res):
    """همزة أول المقطع ساعات بتطلع ضعيفة فالموديل مايسمعهاش؛ مانحسبهاش غلط."""
    if not res:
        return res
    first = res[0]
    keep, dropped = [], False
    for n in first["notes"]:
        m = _DROP_RE.match(n)
        if m:
            got = _HARAKAT.sub("", m.group(1)).replace(" ", "")
            if got and len(got) <= 1 and got in _SOFT_ONSET:
                dropped = True
                continue
        keep.append(n)
    if dropped:
        first = dict(first, notes=keep)
        if not keep and not first["ok"]:
            first["ok"] = True
        res = [first] + res[1:]
    return res


def _bleed_fix(res):
    """أول حرف من الآية اللي بعدها ممكن يدخل في آخر الآية؛ نشيل الزيادة الصغيرة دي."""
    if not res:
        return res
    last = res[-1]
    keep = []
    dropped = False
    for n in last["notes"]:
        m = _EXTRA_RE.match(n)
        if m and len(_HARAKAT.sub("", m.group(1)).replace(" ", "")) <= 2:
            dropped = True
            continue
        keep.append(n)
    if dropped:
        last = dict(last, notes=keep)
        if not keep and not last["ok"]:
            last["ok"] = True
        res = res[:-1] + [last]
    return res


def _letters(t):
    return len(_HARAKAT.sub("", t).replace(" ", ""))


def _run_span(W, st, e, h):
    """يشغّل محرك التجويد على الكلمات st..e. لو وقع، يجرّب حدود قريبة؛ ولو برضه وقع، يسيب الكلمات من غير حكم."""
    for a, b in ((st, e), (st, e - 1), (st, e + 1), (st + 1, e), (st, e - 2)):
        if a < 0 or b > len(W) or b - a < 1:
            continue
        try:
            sc, res = _run([x[2] for x in W[a:b]], h)
            return sc, res, a, b
        except Exception:
            traceback.print_exc()
    res = [{"word": x[2], "ok": True, "madd": [], "notes": [], "unchecked": True} for x in W[st:e]]
    return 0.5, res, st, e


def _run(words, h):
    heard, probs, times = h
    ref = imam.recited(words, heard, riwaya="hafs")
    res = [_fmt(w) for w in imam.listen(
        ref, heard, heard_probs=probs, heard_times=times,
        min_prob=MIN_PROB, min_prob_jali=MIN_PROB_JALI, langs=("ar",),
    )]
    res = _glottal_fix(_onset_fix(_bleed_fix(res)))
    # النقط: كلمة صح = 1، صح بملاحظة = نص، غلط = صفر
    # وأي كلام زيادة أو ناقص بيتخصم على قد طوله، علشان المقطع مايتمدّش على كلام مش فيه
    pts = sum(1 if d["ok"] and not d["notes"] else 0.5 if d["ok"] else 0 for d in res)
    extra = sum(_letters(m.group(1)) for d in res for n in d["notes"]
                for m in [_EXTRA_RE.match(n) or _DROP_RE.match(n)] if m)
    total = max(1, sum(_letters(w) for w in words))
    score = pts / max(len(words), len(res), 1) - extra / total
    return score, res


def _fmt(w):
    return {
        "word": str(w.get("word", "")),
        "ok": bool(w.get("ok", True)),
        "madd": [f'{tr(m.get("name"))}: {m.get("heard", "")}' for m in w.get("madd", [])],
        "notes": [tr(n.get("msg")) for n in w.get("notes", [])],
    }


def _split(res, groups):
    """يقسم نتيجة كذا آية اتقروا في نفَس واحد على الآيات."""
    parts, k, start, g = [], 0, 0, 0
    for idx, d in enumerate(res):
        if g < len(groups) - 1:
            if k < len(groups[g]) and d["word"] == groups[g][k]:
                k += 1
            if k == len(groups[g]):
                parts.append(res[start: idx + 1])
                start, k, g = idx + 1, 0, g + 1
    parts.append(res[start:])
    while len(parts) < len(groups):
        parts.append([])
    return parts


# ---------- هيكل الصوت: نقارن اللي الموديل سمعه بنص المصحف ----------
_SK_MAP = str.maketrans({"ۥ": "و", "ۦ": "ي", "ں": "ن", "ٱ": "ا", "أ": "ء", "إ": "ء", "آ": "ء",
                         "ؤ": "ء", "ئ": "ء", "ى": "ي", "ة": "ت"})
_SK_DROP = re.compile(r"[\u064B-\u065F\u0670\u06D6-\u06E4\u06E7-\u06ED\u0640\u0687\s]")
_RUNS = re.compile(r"(.)\1+")
# الحروف المقطّعة بتتقري بأسمائها: الٓمٓ = ألف لام ميم
_MUQ = {"ا": "ءلف", "ل": "لم", "م": "ميم", "ص": "صد", "ر": "ر", "ك": "كف", "ه": "ه", "ي": "ي",
        "ع": "عين", "ط": "ط", "س": "سين", "ح": "ح", "ق": "قف", "ن": "نون"}


def _is_muq(w):
    return "\u0653" in w and not re.search("[\u064B-\u0650]", w)


def skel(t):
    if isinstance(t, (list, tuple)):
        t = "".join(str(x) for x in t)
    t = str(t)
    if _is_muq(t):
        t = "".join(_MUQ.get(c, c) for c in _SK_DROP.sub("", t).translate(_SK_MAP))
    else:
        t = _SK_DROP.sub("", t).translate(_SK_MAP)
    return _RUNS.sub(r"\1", t.replace("ا", ""))


def _best_span(s, H, w, a):
    """أنهي كلمات من الصفحة اتقرت في المقطع ده؟ بنقارن الهيكل بتاعهم بهيكل اللي اتسمع."""
    import difflib
    W, ends = _stream(s)
    SK = s.setdefault("SK", [skel(x[2]) for x in W])
    starts = [(w, 0.0)]
    for back in (1, 2, 3, 4):
        if w - back >= 0:
            starts.append((w - back, -0.01 * back))         # رجع كام كلمة بعد الوقفة
    if a < len(s["verses"]):
        starts.append((s["vstart"][a], -0.02))              # رجع يعيد الآية من أولها
    if a > 0:
        starts.append((s["vstart"][a - 1], -0.04))          # رجع للآية اللي فاتت
    for ahead in (1, 2):
        if a + ahead < len(s["verses"]):
            starts.append((s["vstart"][a + ahead], -0.04))  # نطّ آية
    seen, best = set(), None
    for st, bias in starts:
        if st in seen or st >= len(W):
            continue
        seen.add(st)
        acc = ""
        for e in range(st + 1, min(len(W), st + 120) + 1):
            acc += SK[e - 1]
            if len(acc) < 0.4 * len(H):
                continue
            if len(acc) > 1.7 * len(H) + 4:
                break
            sm = difflib.SequenceMatcher(None, H, _RUNS.sub(r"\1", acc), autojunk=False)
            floor = (best[0] - bias - 0.01) if best else 0
            if sm.real_quick_ratio() < floor or sm.quick_ratio() < floor:
                continue
            r = sm.ratio() + bias + (0.005 if e in ends else 0)
            if best is None or r > best[0]:
                best = (r, st, e)
        if best and best[0] >= 0.93 and st == w:
            break  # تطابق ممتاز من مكانه: مفيش داعي نجرّب بدايات تانية
    return best


def _heard_letters(h):
    heard = h[0]
    if isinstance(heard, (list, tuple)):
        heard = "".join(str(x) for x in heard)
    return max(1, _letters(str(heard)))


def _stream(s):
    """كل كلمات الصفحة ورا بعض: (رقم الآية، رقم الكلمة في الآية، الكلمة، عدد حروفها)."""
    if "W" not in s:
        W, ends = [], set()
        for a, v in enumerate(s["verses"]):
            for k, w in enumerate(v["words"]):
                W.append((a, k, w, _letters(w)))
            ends.add(len(W))
        s["W"], s["ends"] = W, ends
        s["vstart"] = [next(n for n, x in enumerate(W) if x[0] == a) for a in range(len(s["verses"]))]
    return s["W"], s["ends"]


def _repair_gaps(s):
    """كلمات ماتغطّتش بين مقطعين: لو هيكلها موجود في صوت المقطع اللي جنبها، نمدّه عليها."""
    import difflib
    W, ends = _stream(s)
    spans = s.get("spans", {})
    SK = s.get("SK") or [skel(x[2]) for x in W]
    if not spans:
        return

    def sim(H, st, e):
        return difflib.SequenceMatcher(None, H, _RUNS.sub(r"\1", "".join(SK[st:e])), autojunk=False).ratio()

    for _ in range(3):
        covered = s["words_out"]
        if not covered:
            return
        lo, hi = min(covered), max(covered)
        gaps, n = [], lo
        while n <= hi:
            if n not in covered:
                g0 = n
                while n <= hi and n not in covered:
                    n += 1
                gaps.append((g0, n))
            n += 1
        if not gaps:
            return
        fixed = False
        for g0, g1 in gaps:
            best = None
            for i, (st, e, sc, sm0) in spans.items():
                h = s["segs"].get(i)
                if h is None:
                    continue
                if e == g0:
                    ns, ne = st, g1
                elif st == g1:
                    ns, ne = g0, e
                else:
                    continue
                if ne - ns > 120:
                    continue
                H = skel(h[0])
                sm1 = sim(H, ns, ne)
                if sm1 >= sm0 - 0.02 and (best is None or sm1 > best[0]):
                    best = (sm1, i, ns, ne)
            if best:
                sm1, i, ns, ne = best
                h = s["segs"][i]
                try:
                    nsc, res = _run([x[2] for x in W[ns:ne]], h)
                except Exception:
                    traceback.print_exc()
                    continue
                seg_sec = len(s["samples"][i]) / SR
                tot = max(1, sum(x[3] for x in W[ns:ne]))
                cum = 0
                for k, d in enumerate(res[: ne - ns]):
                    t0 = seg_sec * cum / tot
                    cum += W[ns + k][3]
                    s["words_out"][ns + k] = dict(d, seg=i, t=[round(max(0.0, t0 - 0.15), 2),
                                                             round(min(seg_sec, seg_sec * cum / tot + 0.15), 2)])
                spans[i] = (ns, ne, nsc, sm1)
                fixed = True
        if not fixed:
            return


_NORM = str.maketrans({"أ": "ا", "إ": "ا", "آ": "ا", "ٱ": "ا", "ى": "ي", "ة": "ه", "ؤ": "و", "ئ": "ي"})


def _norm(t):
    return _HARAKAT.sub("", str(t)).translate(_NORM).replace(" ", "")


def _similar(a, b):
    import difflib
    a, b = _norm(a), _norm(b)
    if not a or not b:
        return 0.0
    return difflib.SequenceMatcher(None, a, b, autojunk=False).ratio()


def _drop_stale_notes(s):
    """
    ملاحظات قديمة ملهاش لازمة:
    - "سقط ..." لكلام اتقرا فعلًا في مقطع تاني (القارئ وقف ورجع كمّل)
    - "زيادة ..." لكلمات من الصفحة اتعادت بعد وقفة (الإعادة بعد الوقف جائزة)
    """
    W, _ = _stream(s)
    out = s["words_out"]
    for n, d in list(out.items()):
        if not d["notes"]:
            continue
        keep = []
        for note in d["notes"]:
            m_drop, m_extra = _DROP_RE.match(note), _EXTRA_RE.match(note)
            stale = False
            if m_drop or m_extra:
                txt = (m_drop or m_extra).group(1)
                for a in range(max(0, n - 5), min(len(W), n + 6)):
                    for b in range(a + 1, min(len(W), a + 6) + 1):
                        if not (a <= n < b or b <= n or a > n):
                            continue
                        if _similar(txt, "".join(W[k][2] for k in range(a, b))) < 0.7:
                            continue
                        if m_drop:
                            if a <= n < b:
                                continue  # بيوصف حروف من الكلمة نفسها: غلطة حقيقية
                            # بيوصف كلمات تانية: نشيله من هنا، والكلمات دي تتعلّم لوحدها لو ماتقرتش
                            stale = True
                            for k in range(a, b):
                                o = out.get(k)
                                if o is None:
                                    continue  # هتتعلّم "ماتقرتش" لوحدها
                                if o.get("seg") == d.get("seg") and o["ok"] and not o["notes"]:
                                    out[k] = dict(o, ok=False, notes=["الكلمة دي ماتقرتش"])
                        else:
                            # كلمات من قبل اتعادت
                            if b <= n + 1 and all(k in out for k in range(a, b)):
                                stale = True
                        if stale:
                            break
                    if stale:
                        break
            if not stale:
                keep.append(note)
        if len(keep) != len(d["notes"]):
            nd = dict(d, notes=keep)
            if not keep and not d["ok"] and not d["madd"]:
                nd["ok"] = True
            out[n] = nd


def _step(s, final):
    W, ends = _stream(s)
    segs = s["segs"]
    s.setdefault("w", s["vstart"][min(s["p"], len(s["verses"]) - 1)])
    s.setdefault("words_out", {})
    while s["i"] in segs or (final and s["i"] in s["samples"]):
        i = s["i"]
        s["i"] += 1
        if i not in segs:
            continue  # مقطع فشل تحليله
        h, w = segs[i], s["w"]
        a = W[min(w, len(W) - 1)][0]
        H = skel(h[0])
        if len(H) < 2:
            continue
        found = _best_span(s, H, w, a)
        if not found or found[0] < 0.4:
            continue  # كحة أو كلام مش من الصفحة
        sim, st, e = found
        sc, res, st, e = _run_span(W, st, e, h)
        s.setdefault("spans", {})[i] = (st, e, sc, sim)
        s["w"] = e
        # مكان كل كلمة في تسجيلك (تقريبي بعدد الحروف)، علشان نسمّعك قراءتك
        seg_sec = len(s["samples"][i]) / SR
        tot = max(1, sum(x[3] for x in W[st:e]))
        cum, tpos = 0, {}
        for n in range(st, e):
            t0 = seg_sec * cum / tot
            cum += W[n][3]
            tpos[n] = [round(max(0.0, t0 - 0.15), 2), round(min(seg_sec, seg_sec * cum / tot + 0.15), 2)]
        if len(res) == e - st:
            for n, d in enumerate(res):
                s["words_out"][st + n] = dict(d, seg=i, t=tpos[st + n])
        else:
            k = st
            for d in res:
                while k < e and W[k][2] != d["word"]:
                    k += 1
                if k < e:
                    s["words_out"][k] = dict(d, seg=i, t=tpos[k])
                    k += 1
    if final:
        _repair_gaps(s)
        _drop_stale_notes(s)
    # تجميع النتايج لكل آية
    out = {}
    covered = sorted(s["words_out"])
    if covered:
        lo, hi = covered[0], covered[-1]
        for a in range(len(s["verses"])):
            idx = [n for n, x in enumerate(W) if x[0] == a]
            got = [n for n in idx if n in s["words_out"]]
            if not got:
                continue
            res = []
            for n in idx:
                if n in s["words_out"]:
                    res.append(s["words_out"][n])
                elif lo <= n <= hi:
                    res.append({"word": W[n][2], "ok": False, "madd": [], "notes": ["الكلمة دي ماتقرتش"]})
                else:
                    res.append({"word": W[n][2], "ok": True, "madd": [], "notes": [], "unread": True})
            out[a] = res
    s["out"] = out


@app.post("/review")
def review(sid: str = Form(...)):
    t0 = time.time()
    s = _sess(sid)
    if not s:
        return JSONResponse({"error": "الجلسة انتهت، ابدأ تاني"}, status_code=400)
    try:
        with s["lock"]:
            try:
                _step(s, final=True)
            except Exception:
                traceback.print_exc()
        result, errors = [], 0
        for k in range(len(s["verses"])):
            r = s["out"].get(k)
            if r is None:
                result.append({"i": k, "read": False})
                continue
            errors += sum(1 for d in r if not d.get("unread") and (not d["ok"] or d["notes"]))
            result.append({"i": k, "read": True, "words": r})
        W, _ = _stream(s)
        lab = lambda n: f'{W[n][0]}:{W[n][1]}' if n < len(W) else "end"
        dbg = []
        for i in sorted(s["samples"]):
            sp = s.get("spans", {}).get(i)
            h = s["segs"].get(i)
            heard = "" if h is None else (h[0] if isinstance(h[0], str) else " ".join(map(str, h[0])))
            dbg.append({"seg": i, "sec": round(len(s["samples"][i]) / SR, 1),
                        "span": None if not sp else [lab(sp[0]), lab(sp[1] - 1)],
                        "score": None if not sp else round(sp[3], 2), "heard": heard[:80]})
        stats = dict(s["stats"], review_ms=int((time.time() - t0) * 1000),
                     segments=len(s["samples"]), analysed=len(s["segs"]),
                     ratio=0, segs=dbg)
        # الجلسة بتفضل 30 دقيقة (ممكن تتراجع تاني لو مقطع اتأخر)
        return {"page": s["page_no"], "errors": errors, "verses": result, "stats": stats}
    except Exception as e:
        err = "".join(traceback.format_exception(type(e), e, e.__traceback__))[-1500:]
        return JSONResponse({"error": "حصل خطأ في المراجعة", "details": err}, status_code=500)



# ================= المتون =================
# النص بينزل حرفيًا من مشروع OpenITI (منقول من المكتبة الشاملة) وقت بناء السيرفر،
# ومش مكتوب يدويًا، علشان يبقى زي الأصل بالظبط.
MUTUN = {
    "tuhfa": {
        "title": "تحفة الأطفال والغلمان في تجويد القرآن",
        "author": "سليمان الجمزوري (ت 1198 هـ)",
        "url": "https://raw.githubusercontent.com/OpenITI/1225AH/master/data/1208SulaymanJamzuriAffandi/"
               "1208SulaymanJamzuriAffandi.TuhfatAtfal/1208SulaymanJamzuriAffandi.TuhfatAtfal.JK000963-ara1",
    },
    "jazariyya": {
        "title": "المقدمة فيما يجب على قارئ القرآن أن يعلمه (الجزرية)",
        "author": "ابن الجزري (ت 833 هـ)",
        "url": "https://raw.githubusercontent.com/OpenITI/0850AH/master/data/0833IbnJazari/"
               "0833IbnJazari.ManzumaJazariyya/0833IbnJazari.ManzumaJazariyya.Shamela0012093-ara1",
    },
}
MUTUN_DIR = os.environ.get("MUTUN_DIR", "/mutun")
_MUTUN_CACHE = {}
_TAGS = re.compile(r"(~~)?Page[VP\d]+|\bms\d+\b|~~")


def _matn_raw(key):
    path = os.path.join(MUTUN_DIR, key + ".txt")
    if os.path.isfile(path):
        with open(path, encoding="utf-8") as f:
            return f.read()
    txt = urllib.request.urlopen(MUTUN[key]["url"], timeout=20).read().decode("utf-8")
    try:
        os.makedirs(MUTUN_DIR, exist_ok=True)
        with open(path, "w", encoding="utf-8") as f:
            f.write(txt)
    except Exception:
        pass
    return txt


def parse_matn(txt):
    """يحوّل ملف OpenITI لأبواب وأبيات (صدر/عجز)."""
    if "#META#Header#End#" in txt:
        txt = txt.split("#META#Header#End#", 1)[1]
    sections, cur, n = [], None, 0
    for raw in txt.splitlines():
        line = _TAGS.sub(" ", raw).strip()
        if not line:
            continue
        is_head = line.startswith("###") or line.lstrip("# ").startswith("|")
        body = line.lstrip("#").strip()
        if is_head:
            title = re.sub(r"^[\s|$]*(\d+\s*-\s*)?", "", body).strip(" |$")
            if title:
                cur = {"title": title, "verses": []}
                sections.append(cur)
            continue
        body = body.strip()
        if body.startswith("(") and body.endswith(")"):
            body = body[1:-1]
        parts = None
        if "%" in body:
            parts = body.split("%", 1)
        elif " ... " in body or "..." in body:
            parts = re.split(r"\s*\.\.\.\s*", body, maxsplit=1)
        if not parts or len(parts) != 2:
            continue
        a, b = (re.sub(r"\s+", " ", p).strip(" ()") for p in parts)
        if not a or not b:
            continue
        if cur is None:
            cur = {"title": "المقدمة", "verses": []}
            sections.append(cur)
        n += 1
        cur["verses"].append({"n": n, "a": a, "b": b})
    return [x for x in sections if x["verses"]], n


@app.get("/mutun")
def mutun():
    out = []
    for key, meta in MUTUN.items():
        if key not in _MUTUN_CACHE:
            try:
                secs, n = parse_matn(_matn_raw(key))
                _MUTUN_CACHE[key] = {"key": key, "title": meta["title"], "author": meta["author"],
                                     "source": "OpenITI / المكتبة الشاملة", "count": n, "sections": secs}
            except Exception as e:
                traceback.print_exc()
                out.append({"key": key, "title": meta["title"], "author": meta["author"], "error": str(e)})
                continue
        out.append(_MUTUN_CACHE[key])
    return out
