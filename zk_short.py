#!/usr/bin/env python3
"""ZuzuWaKiki short-video engine: story -> images -> voices -> captions -> 9:16 video.

Sources (each with automatic failover to the next):
  story : ModelScope chat (Qwen4-35B-A3B -> Qwen3.8-27B -> GLM-4.7-Flash)
  images: ModelScope Z-Image-Turbo -> Cloudflare Workers AI FLUX-2 Klein (when CF_* secrets exist)
  voices: Gemini TTS (whole episode, 2 voices, 1 request) -> NAMAA Saudi TTS on CPU (per line)
Env: MS_TOKEN, GEMINI_KEY (required), CF_ACCOUNT_ID + CF_API_TOKEN (optional), OUT_DIR (default ./out)
"""
import base64, datetime, json, os, re, subprocess, sys, time, urllib.error, urllib.request
from zoneinfo import ZoneInfo

import cv2
import numpy as np

MS = "https://api-inference.modelscope.ai/"
TOK = os.environ.get("MS_TOKEN", "")
OUT = os.path.abspath(os.environ.get("OUT_DIR", "out"))
W, H, FPS = 1080, 1920, 30
CHAT_MODELS = ["Qwen/Qwen4-35B-A3B", "Qwen/Qwen3.8-27B", "zai-org/GLM-4.7-Flash"]
IMG_MODEL = "Tongyi-MAI/Z-Image-Turbo"
STYLE = ("Vertical 9:16 Pixar-style 3D cartoon, soft cinematic lighting, vibrant warm colors, "
         "high detail, clean composition, no text, no letters, no watermark.")
CHARS = {
    "kiki": "Kiki: a cheerful little girl about 7 years old, big curly dark-brown hair, big brown eyes, "
            "bright yellow zip jacket over a white t-shirt, light denim shorts, white socks, mustard sneakers",
    "zuzu": "Zuzu: a curious little boy about 7 years old, short spiky black hair, big round black glasses, "
            "plain green t-shirt, brown shorts, white sneakers with blue details",
}
RIYADH = ZoneInfo("Asia/Riyadh")


def log(*a):
    print(datetime.datetime.now(RIYADH).strftime("%H:%M:%S"), *a, flush=True)


def ms_req(method, path, body=None, extra=None, timeout=90):
    h = {"Authorization": f"Bearer {TOK}", "Content-Type": "application/json"}
    h.update(extra or {})
    data = json.dumps(body).encode() if body is not None else None
    req = urllib.request.Request(MS + path, data=data, headers=h, method=method)
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.load(r)


# ---------------------------------------------------------------- story
STORY_PROMPT = """اكتب حلقة قصيرة جداً لقناة يوتيوب شورتس للأطفال اسمها «زوزو وكيكي».
الشخصيات: كيكي (بنت، مرحة وسريعة البديهة) وزوزو (ولد، فضولي ويحب الأسئلة، يلبس نظارة).
الموضوع: {topic}
الشروط:
- اللهجة سعودية بيضاء مفهومة للأطفال، جمل قصيرة وواضحة، بدون كلمات صعبة.
- 7 لقطات بالضبط، كل لقطة يتكلم فيها شخص واحد فقط سطر واحد من 8 إلى 16 كلمة.
- المجموع الكلي للكلام بين 85 و110 كلمة حتى تكون الحلقة قرابة 40 ثانية.
- أول لقطة تبدأ بسؤال أو موقف مشوّق يشد الطفل من أول ثانية.
- في الوسط معلومة صحيحة ومفيدة يفهمها طفل عمره 6 سنوات.
- آخر لقطة تختم بسؤال لطيف للمشاهد عن نفس الموضوع يجاوب عليه في التعليقات.
- استخدم كلمات سعودية فقط: «وش» بدل «شو»، «كذا» بدل «هيك»، «زين» بدل «منيح»، «وش رأيك» أو «تتوقعون» بدل «تفتكرون».
- كل شخصية ترد على الثانية، ولا تسأل الشخصية وتجاوب نفسها في نفس السطر.
- بدون أي ذكر لعدد الحلقات أو جدول النشر أو كلمة «شورتس».
- المعلومات العلمية لازم تكون صحيحة 100% ومعروفة، لا تخترع ولا تبسّط لدرجة الخطأ.
- حدد مكان واحد مناسب للموضوع للحلقة كلها (setting) بالإنجليزية بتفاصيل خلفية غنية، مثل حديقة فيها زهور ونحل وخلية.
- لكل لقطة وصف مشهد بالإنجليزية (scene) يذكر حركة الشخصيات وتعابير وجوههم وعناصر الموضوع الظاهرة في الصورة (مثل النحل والزهور)، بدون أي نص مكتوب في الصورة.
أعد JSON فقط بهذا الشكل بدون أي شرح:
{{"title": "عنوان قصير جذاب", "setting": "English setting description", "shots": [{{"speaker": "kiki" أو "zuzu", "line": "الكلام", "scene": "English scene description"}}]}}"""

REVIEW_PROMPT = """أنت مدقق علمي ولغوي لمحتوى أطفال. راجع هذه الحلقة:
{story}
1) صحح أي معلومة علمية غير دقيقة أو خاطئة في الكلام (line) بحيث تصير صحيحة 100% وبنفس الأسلوب واللهجة السعودية البيضاء.
2) صحح الأخطاء الإملائية والنحوية، واستبدل أي كلمة غير سعودية (مثل شو، هيك، منيح) بمقابلها السعودي.
3) لا تغيّر عدد اللقطات ولا المتكلم ولا وصف المشاهد، وخل طول كل سطر من 8 إلى 16 كلمة.
4) اسم البنت «كيكي» واسم الولد «زوزو» بهذا الإملاء بالضبط.
أعد JSON فقط بنفس الشكل تماماً بدون أي شرح."""

TOPICS = [
    "ليش السماء لونها أزرق", "ليش لازم نشرب ماء كثير", "كيف النحلة تسوي العسل", "ليش القمر يتغير شكله",
    "ليش نغسل أيدينا قبل الأكل", "كيف تطلع النبتة من البذرة", "ليش الجمل يصبر على العطش",
    "وش يصير لما ننام", "ليش البحر مالح", "كيف يطير الطير", "ليش لازم نرتب ألعابنا", "من وين يجي المطر",
]


def topic_for_today():
    day = datetime.datetime.now(RIYADH).timetuple().tm_yday
    slot = int(os.environ.get("SLOT", "0"))
    return TOPICS[(day * 3 + slot) % len(TOPICS)]


NAME_FIX = {"كيتي": "كيكي", "كيكى": "كيكي", "كيكيّ": "كيكي", "زوزوو": "زوزو", "زوزي": "زوزو"}


def fix_names(text):
    for bad, good in NAME_FIX.items():
        text = re.sub(rf"(?<!\w){bad}(?!\w)", good, text)
    return text


def parse_story(text):
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.S)
    m = re.search(r"\{.*\}", text, flags=re.S)
    if not m:
        raise ValueError("no JSON in reply")
    st = json.loads(m.group(0))
    shots = st.get("shots") or []
    if not (5 <= len(shots) <= 9):
        raise ValueError(f"bad shot count {len(shots)}")
    for s in shots:
        s["speaker"] = "kiki" if "kiki" in str(s.get("speaker", "")).lower() or "كيكي" in str(s.get("speaker", "")) else "zuzu"
        s["line"] = fix_names(str(s.get("line", "")))
        if not s["line"].strip() or not str(s.get("scene", "")).strip():
            raise ValueError("empty line/scene")
    words = sum(len(s["line"].split()) for s in shots)
    if not (60 <= words <= 140):
        raise ValueError(f"word count {words} out of range")
    return st


def make_story(topic):
    last = None
    for model in CHAT_MODELS:
        for attempt in range(2):
            try:
                j = ms_req("POST", "v1/chat/completions", {
                    "model": model, "max_tokens": 2500, "temperature": 0.8, "enable_thinking": False,
                    "messages": [{"role": "user", "content": STORY_PROMPT.format(topic=topic)}]}, timeout=180)
                msg = j["choices"][0]["message"]
                st = parse_story(msg.get("content") or "")
                st.setdefault("setting", "a bright cozy place related to the topic, rich detailed background")
                rv = ms_req("POST", "v1/chat/completions", {
                    "model": model, "max_tokens": 2500, "temperature": 0.2, "enable_thinking": False,
                    "messages": [{"role": "user", "content": REVIEW_PROMPT.format(
                        story=json.dumps(st, ensure_ascii=False))}]}, timeout=180)
                fixed = parse_story(rv["choices"][0]["message"].get("content") or "")
                if len(fixed["shots"]) == len(st["shots"]):
                    for a, b in zip(st["shots"], fixed["shots"]):
                        a["line"] = b["line"]
                    st["title"] = fixed.get("title") or st["title"]
                log("story OK", model, "| reviewed |", st["title"])
                return st
            except Exception as e:  # noqa: BLE001 - failover on any source error
                last = f"{model}: {e}"
                log("story fail", last[:200])
                if "429" in str(e):
                    time.sleep(35)
    raise RuntimeError(f"all story sources failed: {last}")


# ---------------------------------------------------------------- images
def scene_prompt(shot, setting):
    who = [CHARS[k] for k in ("kiki", "zuzu")]
    return (f"{STYLE} Two characters together in the same scene, full detailed background (not plain, not white). "
            f"{who[0]}. {who[1]}. Setting: {setting}. Action: {shot['scene']}")


def images_modelscope(shots, seed, folder, setting):
    tasks = {}
    for i, s in enumerate(shots):
        j = ms_req("POST", "v1/images/generations",
                   {"model": IMG_MODEL, "prompt": scene_prompt(s, setting), "size": "768x1344", "seed": seed},
                   {"X-ModelScope-Async-Mode": "true"})
        tasks[i] = j["task_id"]
    done, t0 = {}, time.time()
    while len(done) < len(tasks) and time.time() - t0 < 600:
        for i, tid in tasks.items():
            if i in done:
                continue
            s = ms_req("GET", f"v1/tasks/{tid}", None, {"X-ModelScope-Task-Type": "image_generation"})
            if s.get("task_status") == "SUCCEED":
                p = os.path.join(folder, f"shot{i:02d}.png")
                urllib.request.urlretrieve(s["output_images"][0], p)
                done[i] = p
                log(f"image {i} OK ({round(time.time() - t0)}s)")
            elif s.get("task_status") == "FAILED":
                raise RuntimeError(f"modelscope image {i} failed")
        time.sleep(4)
    if len(done) < len(tasks):
        raise RuntimeError("modelscope images timed out")
    return [done[i] for i in range(len(shots))]


def images_cloudflare(shots, seed, folder, setting):
    acc, tok = os.environ.get("CF_ACCOUNT_ID"), os.environ.get("CF_API_TOKEN")
    if not (acc and tok):
        raise RuntimeError("cloudflare not configured")
    out = []
    for i, s in enumerate(shots):
        url = f"https://api.cloudflare.com/client/v4/accounts/{acc}/ai/run/@cf/black-forest-labs/flux-2-klein-9b"
        bnd = "zkboundary7"
        fields = {"prompt": scene_prompt(s, setting), "width": "768", "height": "1344", "seed": str(seed)}
        body = b"".join(f"--{bnd}\r\nContent-Disposition: form-data; name=\"{k}\"\r\n\r\n{v}\r\n".encode() for k, v in fields.items())
        body += f"--{bnd}--\r\n".encode()
        req = urllib.request.Request(url, data=body, method="POST", headers={
            "Authorization": f"Bearer {tok}", "Content-Type": f"multipart/form-data; boundary={bnd}"})
        with urllib.request.urlopen(req, timeout=120) as r:
            j = json.load(r)
        p = os.path.join(folder, f"shot{i:02d}.png")
        with open(p, "wb") as f:
            f.write(base64.b64decode(j["result"]["image"]))
        out.append(p)
        log(f"image {i} OK (cloudflare)")
    return out


def make_images(shots, folder, setting):
    seed = int(datetime.datetime.now(RIYADH).strftime("%Y%m%d")) % 2_000_000_000
    last = None
    for name, fn in (("modelscope", images_modelscope), ("cloudflare", images_cloudflare)):
        try:
            return fn(shots, seed, folder, setting), name
        except Exception as e:  # noqa: BLE001
            last = f"{name}: {e}"
            log("images fail", last[:200])
    raise RuntimeError(f"all image sources failed: {last}")


# ---------------------------------------------------------------- voices
GEM_URL = "https://generativelanguage.googleapis.com/v1beta/interactions"
GEM_MODEL = os.environ.get("GEM_TTS_MODEL", "gemini-3.8-flash-tts")
GEM_VOICES = {"kiki": ("Kiki", "Leda", "Saudi Arabic dialect, cheerful little 7-year-old girl, playful and lively"),
              "zuzu": ("Zuzu", "Fenrir", "Saudi Arabic dialect, curious little 7-year-old boy, excited")}
REF_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "assets", "voices")
_NAMAA = None


def duration(path):
    r = subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0", path],
                       capture_output=True, text=True, check=True)
    return float(r.stdout.strip())


def silences(path, db=-38, d=0.18):
    r = subprocess.run(["ffmpeg", "-hide_banner", "-i", path, "-af", f"silencedetect=n={db}dB:d={d}", "-f", "null", "-"],
                       capture_output=True, text=True)
    st = [float(x) for x in re.findall(r"silence_start: ([\d.]+)", r.stderr)]
    en = [float(x) for x in re.findall(r"silence_end: ([\d.]+)", r.stderr)]
    total = duration(path)
    if len(en) < len(st):
        en.append(total)
    return list(zip(st, en)), total


def speech_span(path):
    """Start/end of speech inside a clip (trims leading/trailing silence)."""
    sil, total = silences(path, -40, 0.15)
    a = sil[0][1] if sil and sil[0][0] < 0.05 else 0.0
    b = sil[-1][0] if sil and sil[-1][1] >= total - 0.05 else total
    return a, max(b, a + 0.3), total


def approx_words(text, a, b):
    ws = text.split()
    weights = [max(len(re.sub(r"[^\w]", "", w)), 1) + 1.5 for w in ws]
    tot, t, out = sum(weights), a, []
    for w, k in zip(ws, weights):
        d = (b - a) * k / tot
        out.append((t, t + d, w))
        t += d
    return out


def _find_audio(o):
    if isinstance(o, dict):
        for k in ("data", "audio"):
            v = o.get(k)
            if isinstance(v, str) and len(v) > 1000:
                return v, o.get("mime_type") or o.get("mimeType") or ""
        for v in o.values():
            r = _find_audio(v)
            if r:
                return r
    if isinstance(o, list):
        for v in o:
            r = _find_audio(v)
            if r:
                return r
    return None


def gemini_dialogue(shots, path):
    key = os.environ.get("GEMINI_KEY")
    if not key:
        raise RuntimeError("GEMINI_KEY missing")
    content = [{"type": "text", "text": s["line"], "annotations": [{
        "type": "speech_metadata", "speaker": GEM_VOICES[s["speaker"]][0], "style": GEM_VOICES[s["speaker"]][2]}]}
        for s in shots]
    body = {"model": GEM_MODEL, "input": [{"type": "user_input", "content": content}], "response_format": {"type": "audio"},
            "generation_config": {"speech_config": {"speakers": [
                {"speaker": v[0], "voice": v[1]} for v in GEM_VOICES.values()]}}}
    req = urllib.request.Request(GEM_URL, data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json", "x-goog-api-key": key})
    try:
        j = json.load(urllib.request.urlopen(req, timeout=300))
    except urllib.error.HTTPError as e:
        raise RuntimeError(f"gemini HTTP {e.code}: {e.read().decode()[:300]}") from e
    got = _find_audio(j)
    if not got:
        raise RuntimeError("gemini returned no audio")
    raw = base64.b64decode(got[0])
    if raw[:4] == b"RIFF":
        with open(path, "wb") as f:
            f.write(raw)
    else:
        import wave
        rate = int(got[1].split("rate=")[1].split(";")[0]) if "rate=" in got[1] else 24000
        with wave.open(path, "wb") as w:
            w.setnchannels(1)
            w.setsampwidth(2)
            w.setframerate(rate)
            w.writeframes(raw)


def split_dialogue(path, shots):
    """Cut one dialogue recording into per-line speech spans using the pauses between turns."""
    n = len(shots)
    sil, total = silences(path)
    head = sil[0][1] if sil and sil[0][0] < 0.05 else 0.0
    tail = sil[-1][0] if sil and sil[-1][1] >= total - 0.05 else total
    inner = [x for x in sil if x[0] > head + 0.2 and x[1] < tail - 0.2]
    lens = [max(len(s["line"]), 1) for s in shots]
    tot = sum(lens)
    expect, acc = [], 0
    for ln in lens[:-1]:
        acc += ln
        expect.append(head + (tail - head) * acc / tot)
    if len(inner) >= n - 1:
        # pick n-1 pauses in time order that sit closest to the expected turn boundaries (longer pauses preferred)
        m, k = len(inner), n - 1
        cost = [[abs((x[0] + x[1]) / 2 - e) - 0.8 * (x[1] - x[0]) for x in inner] for e in expect]
        inf = float("inf")
        dp = [[inf] * m for _ in range(k)]
        back = [[-1] * m for _ in range(k)]
        for j in range(m):
            dp[0][j] = cost[0][j]
        for i in range(1, k):
            best, bj = inf, -1
            for j in range(m):
                if j - 1 >= 0 and dp[i - 1][j - 1] < best:
                    best, bj = dp[i - 1][j - 1], j - 1
                if bj >= 0:
                    dp[i][j] = best + cost[i][j]
                    back[i][j] = bj
        j = min(range(m), key=lambda x: dp[k - 1][x])
        picks = []
        for i in range(k - 1, -1, -1):
            picks.append(j)
            j = back[i][j]
        cuts = [inner[p] for p in reversed(picks)]
    else:  # not enough clear pauses: split proportionally to line length
        cuts = [(p - 0.05, p + 0.05) for p in expect]
    spans, start = [], head
    for c in cuts:
        spans.append((start, c[0]))
        start = c[1]
    spans.append((start, tail))
    return spans, total


def namaa_line(text, speaker, path):
    global _NAMAA
    import torch
    import torchaudio
    if _NAMAA is None:
        from chatterbox.mtl_tts import ChatterboxMultilingualTTS
        from huggingface_hub import hf_hub_download
        from safetensors.torch import load_file
        torch.set_num_threads(os.cpu_count() or 2)
        m = ChatterboxMultilingualTTS.from_pretrained(device="cpu")
        m.t3.load_state_dict(load_file(hf_hub_download("NAMAA-Space/NAMAA-Saudi-TTS", "t3_mtl23ls_v2.safetensors"),
                                       device="cpu"))
        m.t3.eval()
        _NAMAA = m
    torch.manual_seed(7)
    wav = _NAMAA.generate(text, language_id="ar", audio_prompt_path=os.path.join(REF_DIR, f"{speaker}_ref.wav"),
                          exaggeration=0.6, temperature=0.8, cfg_weight=0.5)
    torchaudio.save(path, wav, _NAMAA.sr)


def make_voices(shots, folder, lead=0.45, gap=0.30):
    """Returns (segments, total, audio_path, source). Gemini first (one request per episode), NAMAA per line next."""
    try:
        path = os.path.join(folder, "dialogue.wav")
        gemini_dialogue(shots, path)
        spans, dur = split_dialogue(path, shots)
        segments = []
        for i, (s, (a, b)) in enumerate(zip(shots, spans)):
            t0 = 0.0 if i == 0 else lead + (spans[i - 1][1] + a) / 2
            segments.append({"speaker": s["speaker"], "audio": path, "off": lead, "t0": t0,
                             "words": approx_words(s["line"], a, b)})
        total = lead + dur + 0.5
        for i, seg in enumerate(segments):
            seg["t1"] = segments[i + 1]["t0"] if i + 1 < len(segments) else total
        log(f"voices OK via gemini ({dur:.1f}s)")
        return segments, total, build_audio(segments, folder, total, single=True), "gemini"
    except Exception as e:  # noqa: BLE001 - failover to the next voice source
        log("voices fail via gemini:", str(e)[:200])
    segments, t = [], 0.0
    for i, s in enumerate(shots):
        path = os.path.join(folder, f"line{i:02d}.wav")
        namaa_line(s["line"], s["speaker"], path)
        a, b, _ = speech_span(path)
        off = t + (lead if i == 0 else 0)
        segments.append({"speaker": s["speaker"], "audio": path, "words": approx_words(s["line"], a, b),
                         "off": off, "t0": t, "t1": off + b + gap})
        t = off + b + gap
        log(f"voice {i} OK via namaa")
    total = t + 0.6
    segments[-1]["t1"] = total
    return segments, total, build_audio(segments, folder, total), "namaa"


# ---------------------------------------------------------------- captions
def ass_time(t):
    t = max(t, 0)
    return f"{int(t // 3600)}:{int(t % 3600 // 60):02d}:{t % 60:05.2f}"


def ass_escape(s):
    return s.replace("\\", "").replace("{", "(").replace("}", ")")


def clean_word(w):
    return re.sub(r"[.,،؛:\"'«»()\[\]…-]", "", w).strip()


def bgr(hex_rgb):
    h = hex_rgb.lstrip("#")
    return f"&H00{h[4:6]}{h[2:4]}{h[0:2]}&"


# speaker palettes (fill colors), dark outer outline, white inner border
PALETTE = {"kiki": ["#FFD500", "#FF8A1F", "#FF5FA2", "#FFC23D"],
           "zuzu": ["#4BE36B", "#36C5FF", "#B6F03C", "#7FD8FF"]}
NAME_AR = {"kiki": "كيكي", "zuzu": "زوزو"}
DARK = "&H00451A0D&"
CAP_X, CAP_Y = 540, 1470
GROUP = 2


def sticker(layer_start, layer_end, start, end, style, pos, tags, text):
    """Two-layer sticker text: thick dark outline under, colored fill with white rim on top."""
    base = f"\\an5\\pos({pos[0]},{pos[1]}){tags}"
    under = f"Dialogue: 0,{ass_time(start)},{ass_time(end)},{style},,0,0,0,,{{{base}\\bord26\\3c{DARK}\\1c{DARK}\\shad7\\4c&H64000000&}}{text}"
    over = f"Dialogue: 1,{ass_time(start)},{ass_time(end)},{style},,0,0,0,,{{{base}\\bord10\\3c&H00FFFFFF&\\shad0}}{text}"
    return [under, over]


def build_ass(segments, title, path):
    head = f"""[Script Info]
ScriptType: v4.00+
PlayResX: {W}
PlayResY: {H}
WrapStyle: 2
ScaledBorderAndShadow: yes

[V4+ Styles]
Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding
Style: Cap,Lalezar,166,&H0000D5FF,&H0000D5FF,&H00FFFFFF,&H64000000,0,0,0,0,100,100,0,0,1,10,0,5,40,40,0,-1
Style: Name,Baloo Bhaijaan 2,80,&H00FFFFFF,&H00FFFFFF,&H00FFFFFF,&H64000000,-1,0,0,0,100,100,0,0,1,6,0,5,40,40,0,-1
Style: Title,Lalezar,128,&H00FFFFFF,&H00FFFFFF,&H00FFFFFF,&H64000000,0,0,0,0,100,100,0,0,1,10,0,5,40,40,0,-1

[Events]
Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text
"""
    ev = []
    pop = "\\fscx30\\fscy30\\frz-6\\t(0,140,\\fscx118\\fscy118\\frz2)\\t(140,260,\\fscx100\\fscy100\\frz0)"
    ev += sticker(0, 1, 0.15, 3.0, "Title", (540, 330), f"\\fad(0,280)\\1c{bgr('#FFE14D')}{pop}", ass_escape(title))
    gi = 0
    for seg in segments:
        pal = PALETTE[seg["speaker"]]
        words = [(a, b, clean_word(w)) for a, b, w in seg["words"]]
        words = [x for x in words if x[2]]
        if not words:
            continue
        name_tags = f"\\1c{bgr(pal[0])}\\fad(120,120)"
        ev += sticker(0, 1, seg["off"] + words[0][0] - 0.05, seg["off"] + words[-1][1] + 0.2, "Name",
                      (CAP_X, CAP_Y - 165), name_tags, NAME_AR[seg["speaker"]])
        for k in range(0, len(words), GROUP):
            grp = words[k:k + GROUP]
            color = bgr(pal[gi % len(pal)])
            tilt = -4 if gi % 2 else 4
            gi += 1
            for j, (a, b, _) in enumerate(grp):
                start = seg["off"] + a
                nxt = k + j + 1
                end = seg["off"] + (words[nxt][0] if nxt < len(words) else b + 0.18)
                text = ass_escape(" ".join(w for _, _, w in grp[:j + 1]))
                if j == 0:
                    anim = (f"\\fscx35\\fscy35\\frz{tilt}\\t(0,120,\\fscx116\\fscy116\\frz{-tilt / 2:.0f})"
                            f"\\t(120,230,\\fscx100\\fscy100\\frz0)")
                else:
                    anim = "\\fscx108\\fscy108\\t(0,140,\\fscx100\\fscy100)"
                fade = "\\fad(0,90)" if j == len(grp) - 1 else ""
                ev += sticker(0, 1, start, end, "Cap", (CAP_X, CAP_Y), f"\\1c{color}{anim}{fade}", text)
    with open(path, "w", encoding="utf-8") as f:
        f.write(head + "\n".join(ev) + "\n")


# ---------------------------------------------------------------- talking mouths (LivePortrait lip retargeting)
HERE = os.path.dirname(os.path.abspath(__file__))
FACE_MODEL = os.path.join(HERE, "assets", "models", "face_yunet.onnx")
LP_DIR = os.environ.get("LP_DIR", os.path.join(HERE, "LivePortrait"))
LIP_RATIOS = (0.0, 0.15, 0.3, 0.45, 0.6)  # mouth-open levels rendered per shot (0 = closed)
_LP = None


def _speaker_face(img, speaker):
    fs = [f for f in _faces(img) if _owner(img, f) == speaker]
    return fs[0] if fs else None


def _faces(img):
    h, w = img.shape[:2]
    det = cv2.FaceDetectorYN.create(FACE_MODEL, "", (w, h), 0.4, 0.3, 50)
    _, f = det.detect(img)
    if f is None:
        return []
    f = sorted(f, key=lambda x: -x[2] * x[3])[:2]
    return [{"box": tuple(int(v) for v in x[:4]), "ml": (float(x[10]), float(x[11])), "mr": (float(x[12]), float(x[13]))}
            for x in f]


def _owner(img, fc):
    x, y, w, h = fc["box"]
    reg = img[min(y + h, img.shape[0] - 1):min(y + int(2.2 * h), img.shape[0]), max(x - w // 4, 0):x + w + w // 4]
    if reg.size == 0:
        return ""
    hsv = cv2.cvtColor(reg, cv2.COLOR_BGR2HSV)
    yellow = ((hsv[..., 0] > 18) & (hsv[..., 0] < 35) & (hsv[..., 1] > 120)).mean()
    green = ((hsv[..., 0] > 40) & (hsv[..., 0] < 85) & (hsv[..., 1] > 90)).mean()
    return "kiki" if yellow > green else "zuzu"


def _liveportrait():
    """Load LivePortrait (github.com/KwaiVGI/LivePortrait, MIT) once; CPU unless a GPU is present."""
    global _LP
    if _LP is None:
        import torch
        sys.path.insert(0, LP_DIR)
        cwd = os.getcwd()
        os.chdir(LP_DIR)
        try:
            from src.config.inference_config import InferenceConfig
            from src.config.crop_config import CropConfig
            from src.live_portrait_wrapper import LivePortraitWrapper
            from src.utils.cropper import Cropper
            cfg = InferenceConfig()
            cfg.flag_force_cpu = not torch.cuda.is_available()
            cfg.flag_use_half_precision = not cfg.flag_force_cpu
            wrapper = LivePortraitWrapper(inference_cfg=cfg)
            cropper = Cropper(crop_cfg=CropConfig(), flag_force_cpu=cfg.flag_force_cpu)
        finally:
            os.chdir(cwd)
        _LP = (wrapper, cropper, torch)
    return _LP


def lip_levels(img_path, speaker, folder, i):
    """Render the speaker's own mouth at every LIP_RATIOS level (same face, same pose) and paste back only the
    mouth area. Returns the list of full-size level images, or None."""
    bgr = cv2.imread(img_path)
    face = _speaker_face(bgr, speaker)
    if face is None:
        log(f"mouth {i}: speaker face not found")
        return None
    x, y, w, h = face["box"]
    side = min(int(2.0 * max(w, h)), bgr.shape[0], bgr.shape[1])
    cx, cy = x + w // 2, y + int(h * 0.45)
    x0 = min(max(cx - side // 2, 0), bgr.shape[1] - side)
    y0 = min(max(cy - side // 2, 0), bgr.shape[0] - side)
    crop = cv2.cvtColor(cv2.resize(bgr[y0:y0 + side, x0:x0 + side], (256, 256), interpolation=cv2.INTER_AREA),
                        cv2.COLOR_BGR2RGB)
    lp, cropper, torch = _liveportrait()
    with torch.no_grad():
        lmk = cropper.calc_lmk_from_cropped_image(crop)
        if lmk is None:
            log(f"mouth {i}: no landmarks")
            return None
        src = lp.prepare_source(crop)
        info = lp.get_kp_info(src)
        feat = lp.extract_feature_3d(src)
        xs = lp.transform_keypoint(info)
        outs = []
        for r in LIP_RATIOS:
            xd = xs + lp.retarget_lip(xs, lp.calc_combined_lip_ratio([[r]], lmk)).reshape(xs.shape)
            xd = lp.stitching(xs, xd)
            o = lp.parse_output(lp.warp_decode(feat, xs, xd)["out"])[0]
            outs.append(cv2.resize(cv2.cvtColor(o, cv2.COLOR_RGB2BGR), (side, side), interpolation=cv2.INTER_AREA))
    # mouth area = where the levels differ from each other; everything else stays the original pixels
    g = [cv2.cvtColor(o, cv2.COLOR_BGR2GRAY).astype(np.int16) for o in outs]
    diff = np.max([np.abs(gk - g[0]) for gk in g[1:]], axis=0).astype(np.uint8)
    diff = cv2.GaussianBlur(diff, (0, 0), 0.01 * side)
    area = (diff > 10).astype(np.uint8)
    if area.sum() < (0.03 * side) ** 2:
        log(f"mouth {i}: lips did not move")
        return None
    area = cv2.dilate(area, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (int(0.08 * side) | 1,) * 2))
    m = cv2.GaussianBlur(area.astype(np.float32), (0, 0), 0.035 * side)[..., None]
    base = bgr[y0:y0 + side, x0:x0 + side].astype(np.float32)
    paths = []
    for k, o in enumerate(outs):
        full = bgr.copy()
        full[y0:y0 + side, x0:x0 + side] = (o.astype(np.float32) * m + base * (1 - m)).astype(np.uint8)
        p = os.path.join(folder, f"lip{i:02d}_{k}.png")
        cv2.imwrite(p, full)
        paths.append(p)
    return paths


def make_mouths(shots, images, folder):
    out = []
    for i, (s, p) in enumerate(zip(shots, images)):
        try:
            out.append(lip_levels(p, s["speaker"], folder, i))
        except Exception as e:  # noqa: BLE001 - mouths are optional, the video still works without them
            log(f"mouth {i}: {str(e)[:160]}")
            out.append(None)
    log(f"mouths ready: {sum(1 for m in out if m)}/{len(shots)}")
    return out


def mouth_flags(audio_path, segments, total):
    """Per video frame mouth openness 0..1 that follows the speaker's voice syllable by syllable:
    loudness relative to the local peak (so it closes between syllables) times loudness relative to the line."""
    raw = subprocess.run(["ffmpeg", "-v", "error", "-i", audio_path, "-ac", "1", "-ar", "16000", "-f", "f32le", "-"],
                         capture_output=True, check=True).stdout
    x = np.frombuffer(raw, np.float32)
    hop = 160  # 10 ms
    env = np.sqrt(np.convolve(x ** 2, np.ones(hop) / hop, mode="same")[::hop])
    env = np.convolve(env, np.ones(6) / 6, mode="same")  # ~60 ms smoothing
    n = int(round(total * FPS))
    open_ = np.zeros(n, np.float32)
    for seg in segments:
        if not seg["words"]:
            continue
        a = int((seg["off"] + seg["words"][0][0]) * 100)
        b = min(int((seg["off"] + seg["words"][-1][1]) * 100), len(env) - 1)
        if b - a < 10:
            continue
        e = env[a:b]
        loud = np.percentile(e, 90) + 1e-6
        local = np.array([e[max(k - 15, 0):k + 16].max() for k in range(len(e))]) + 1e-6  # 300 ms window
        o = (np.clip((e / local - 0.35) / 0.65, 0, 1) * np.clip(e / loud * 1.4, 0, 1)) ** 0.8
        for f in range(int(a / 100 * FPS), min(int(b / 100 * FPS) + 1, n)):
            k = int(round(f / FPS * 100)) - a
            if 0 <= k < len(o):
                open_[f] = max(open_[f], o[k])
    sm = np.convolve(open_, np.array([1, 2, 3, 2, 1], np.float32) / 9, mode="same")  # lips glide, no flicker
    steps = len(LIP_RATIOS) - 1
    lv = np.round(sm * steps).astype(int)
    held, k = lv.copy(), 0
    while k < n:  # every mouth shape stays at least 3 frames (100 ms), like hand-timed animation
        held[k:k + 3] = lv[k]
        k += 3
    return held.astype(np.float32) / steps


# ---------------------------------------------------------------- render
def cover(img):
    h, w = img.shape[:2]
    s = max(W / w, H / h) * 1.14
    img = cv2.resize(img, (int(w * s + 0.5), int(h * s + 0.5)), interpolation=cv2.INTER_LANCZOS4)
    return img


def kenburns_frames(img, n, mode, levels=None, flags=None):
    big = cover(img)
    bigs = [cover(cv2.imread(p)) for p in levels] if levels else None
    bh, bw = big.shape[:2]
    for f in range(n):
        p = f / max(n - 1, 1)
        p = p * p * (3 - 2 * p)
        z = 1.0 + 0.10 * (p if mode % 2 == 0 else 1 - p)
        dx = (bw - W) / 2 * 0.5 * (p - 0.5) * (1 if mode % 3 == 0 else -1) if mode % 4 else 0.0
        dy = (bh - H) / 2 * 0.35 * (0.5 - p)
        cx, cy = bw / 2 + dx, bh / 2 + dy
        m = np.array([[z, 0, W / 2 - z * cx], [0, z, H / 2 - z * cy]], dtype=np.float32)
        src = big
        if bigs is not None:
            o = float(flags[f]) if (flags is not None and f < len(flags)) else 0.0
            src = bigs[int(round(o * (len(bigs) - 1)))]
        yield cv2.warpAffine(src, m, (W, H), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)


def render(images, segments, total, ass_path, audio_path, out_path, mouths=None):
    raw = out_path + ".video.mp4"
    cmd = ["ffmpeg", "-y", "-hide_banner", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "bgr24",
           "-s", f"{W}x{H}", "-r", str(FPS), "-i", "-", "-c:v", "libx264", "-preset", "veryfast", "-crf", "16",
           "-pix_fmt", "yuv420p", raw]
    pr = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    xf = int(0.35 * FPS)
    total_frames = int(round(total * FPS))
    written, prev_tail, last = 0, [], None
    flags = mouth_flags(audio_path, segments, total) if mouths and any(mouths) else None
    for i, (img_path, seg) in enumerate(zip(images, segments)):
        img = cv2.imread(img_path)
        alt = mouths[i] if mouths and mouths[i] else None
        end_t = segments[i + 1]["t0"] if i + 1 < len(segments) else total
        n = max(int(round(end_t * FPS)) - written, 1)
        has_next = i + 1 < len(segments)
        tail = []
        fl = flags[written:written + n] if (flags is not None and alt is not None) else None
        for k, fr in enumerate(kenburns_frames(img, n + (xf if has_next else 0), i, alt, fl)):
            if k >= n:
                tail.append(fr)
                continue
            if k < len(prev_tail):
                a = (k + 1) / (len(prev_tail) + 1)
                fr = cv2.addWeighted(prev_tail[k], 1 - a, fr, a, 0)
            pr.stdin.write(fr.tobytes())
            written += 1
            last = fr
        prev_tail = tail
    while written < total_frames:
        pr.stdin.write(last.tobytes())
        written += 1
    pr.stdin.close()
    if pr.wait() != 0:
        raise RuntimeError("video encode failed")
    ass_arg = ass_path.replace("\\", "/").replace(":", "\\:")
    subprocess.run(["ffmpeg", "-y", "-hide_banner", "-loglevel", "error", "-i", raw, "-i", audio_path,
                    "-vf", f"ass='{ass_arg}'", "-c:v", "libx264", "-preset", "veryfast", "-crf", "20",
                    "-pix_fmt", "yuv420p", "-c:a", "aac", "-b:a", "160k", "-shortest", "-movflags", "+faststart",
                    out_path], check=True)
    os.remove(raw)


def build_audio(segments, folder, total, single=False):
    path = os.path.join(folder, "voice.m4a")
    if single:
        src, lead = segments[0]["audio"], segments[0]["off"]
        flt = (f"aresample=44100,adelay={int(lead * 1000)}|{int(lead * 1000)},apad,atrim=0:{total:.3f},"
               f"loudnorm=I=-15:TP=-1.5,afade=t=out:st={max(total - 0.4, 0):.3f}:d=0.4")
        subprocess.run(["ffmpeg", "-y", "-hide_banner", "-loglevel", "error", "-i", src, "-af", flt,
                        "-c:a", "aac", "-b:a", "160k", path], check=True)
        return path
    parts, filt = [], []
    for k, seg in enumerate(segments):
        parts += ["-i", seg["audio"]]
        filt.append(f"[{k}:a]aresample=44100,adelay={int(seg['off'] * 1000)}|{int(seg['off'] * 1000)}[a{k}]")
    mix = "".join(f"[a{k}]" for k in range(len(segments)))
    filt.append(f"{mix}amix=inputs={len(segments)}:normalize=0,apad,atrim=0:{total:.3f},loudnorm=I=-15:TP=-1.5,"
                f"afade=t=out:st={max(total - 0.4, 0):.3f}:d=0.4[out]")
    subprocess.run(["ffmpeg", "-y", "-hide_banner", "-loglevel", "error", *parts, "-filter_complex", ";".join(filt),
                    "-map", "[out]", "-c:a", "aac", "-b:a", "160k", path], check=True)
    return path


def rerender(folder):
    """Rebuild captions + video for an existing episode folder without new API calls."""
    d = json.load(open(os.path.join(folder, "segments.json"), encoding="utf-8"))
    mouths = d.get("mouths")
    if not mouths or not any(isinstance(m, list) for m in mouths):  # older folder: build the lip levels now
        shots = json.load(open(os.path.join(folder, "story.json"), encoding="utf-8"))["shots"]
        mouths = d["mouths"] = make_mouths(shots, d["images"], folder)
        json.dump(d, open(os.path.join(folder, "segments.json"), "w", encoding="utf-8"), ensure_ascii=False)
    ass = os.path.join(folder, "captions.ass")
    build_ass(d["segments"], d["title"], ass)
    render(d["images"], d["segments"], d["total"], ass, os.path.join(folder, "voice.m4a"),
           os.path.join(folder, "short.mp4"), mouths)
    log("RERENDER DONE", folder)


def main():
    if len(sys.argv) == 3 and sys.argv[1] == "--rerender":
        return rerender(os.path.abspath(sys.argv[2]))
    if not TOK:
        sys.exit("MS_TOKEN missing")
    stamp = datetime.datetime.now(RIYADH).strftime("%Y-%m-%d_%H%M")
    folder = os.path.join(OUT, stamp)
    os.makedirs(folder, exist_ok=True)
    topic = os.environ.get("TOPIC") or topic_for_today()
    log("topic:", topic)
    story = make_story(topic)
    json.dump(story, open(os.path.join(folder, "story.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    shots = story["shots"]
    images, img_src = make_images(shots, folder, story["setting"])
    segments, total, audio, vsrc = make_voices(shots, folder)
    mouths = make_mouths(shots, images, folder)
    json.dump({"segments": segments, "total": total, "images": images, "title": story["title"], "mouths": mouths},
              open(os.path.join(folder, "segments.json"), "w", encoding="utf-8"), ensure_ascii=False)
    ass = os.path.join(folder, "captions.ass")
    build_ass(segments, story["title"], ass)
    out_mp4 = os.path.join(folder, "short.mp4")
    render(images, segments, total, ass, audio, out_mp4, mouths)
    report = {"title": story["title"], "topic": topic, "seconds": round(total, 1), "images": img_src, "voices": vsrc, "talking_mouths": sum(1 for m in mouths if m),
              "file": out_mp4, "shots": len(shots)}
    json.dump(report, open(os.path.join(folder, "report.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    log("DONE", json.dumps(report, ensure_ascii=False))


if __name__ == "__main__":
    main()
