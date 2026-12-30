#!/usr/bin/env python3
"""ZuzuWaKiki short-video engine: story -> images -> voices -> captions -> 9:16 video.

Sources (each with automatic failover to the next):
  idea  : Gemini text (3.8 Flash -> 3.6 Flash -> Flash latest -> 3.5 Flash-Lite) -> ModelScope's big models only
          (DeepSeek V4 Pro -> Kimi K3.1 Pro -> Qwen4 Max -> GLM 5.2 -> DeepSeek V4.1 Flash), repeat-checked
          against all past episodes
  story : Gemini only; written, reviewed by the same writer (five openings scored, logic, facts, dialect), then
          fact-checked by another Gemini model against the source text; any unsupported or exaggerated line means
          the whole story is written again. No Gemini answer = no episode (the slot retries on the next tick).
  images: ModelScope Z-Image-Turbo -> Cloudflare Workers AI FLUX-2 Klein (when CF_* secrets exist); every scene with
          fire carries one fixed line: the children sit clearly far from it
  voices: Gemini TTS only (whole episode, 2 voices, 1 request; 3.8 Flash TTS -> 3.8 Flash-Lite TTS). No voice = no episode.
  mouths: LivePortrait lip retargeting (github.com/KwaiVGI/LivePortrait, MIT) on CPU
  meta  : Gemini writers (description + hashtags + tags) -> fixed template
Run all stages:   python zk_short.py
Run one stage:    python zk_short.py --stage story|images|voices|mouths|video|meta   (folder = EP_DIR)
Every stage records which source worked, every failover, request counts and timing in state.json/report.json.
Ideas: every episode is an amazing true fact (subject from library/fact, facts taken from its Wikipedia article),
       a tale or legend (world, legend, Arabic or fantasy), or "how is it made", or a Saudi occasion from the
       Umm al-Qura + national-days calendar; checked against every past episode read from the GitHub releases.
       Openings and structure are inspired by viral Shorts that the dashboard reverse-engineers daily (data/trends.json).
Env: MS_TOKEN, GEMINI_KEY (required), CF_ACCOUNT_ID + CF_API_TOKEN (optional), OUT_DIR (default ./out),
     EP_DIR (episode folder for --stage), TOPIC (owner's own idea), SLOT, LP_DIR, GH_TOKEN + GITHUB_REPOSITORY (history)
"""
import base64, datetime, html, itertools, json, os, random, re, shutil, subprocess, sys, time, urllib.error, urllib.parse, urllib.request
from zoneinfo import ZoneInfo

import cv2
import numpy as np

MS = "https://api-inference.modelscope.ai/"
TOK = os.environ.get("MS_TOKEN", "")
OUT = os.path.abspath(os.environ.get("OUT_DIR", "out"))
W, H, FPS = 1080, 1920, 30
CHAT_MODELS = ["deepseek-ai/DeepSeek-V4.1-Flash-1017", "deepseek-ai/DeepSeek-V4.1-Flash-1214", "deepseek-ai/DeepSeek-V4.1-Flash"]
# ModelScope chat models for the search-trend hooks only (episodes are written by Gemini alone), in order of quality
# (name prefixes; the newest of each first). ModelScope lists models it does not serve
# ("has no provider supported") or does not open to this account (403), so before each story every candidate is asked
# for one word and only the ones that answer are used (heal_models).
WRITER_PREFS = ["deepseek-ai/DeepSeek-V4-Pro", "moonshotai/Kimi-K3", "Qwen-Ambassador/Qwen4-Max", "zai-org/GLM-5",
                "deepseek-ai/DeepSeek-V4.1-Flash", "Qwen/Qwen3.5-397B", "Qwen-Ambassador/Qwen3.8-Max",
                "Qwen-Ambassador/Qwen3.7-Max", "MiniMax/MiniMax-M", "stepfun-ai/Step-5", "Qwen-Ambassador/Qwen3.7-Plus"]
# When ModelScope retires or renames a model, the engine replaces it on its own (see heal_models): newest models of these
# families that write text, skipping vision, image, audio, code and quantised builds.
MODEL_FAMILIES = ("Qwen/Qwen", "deepseek-ai/DeepSeek", "zai-org/GLM", "ZhipuAI/GLM", "moonshotai/Kimi", "MiniMax/MiniMax")
MODEL_SKIP = re.compile(r"VL|Vision|Image|Omni|Audio|TTS|ASR|OCR|Coder|Embed|Math|GGUF|AWQ|GPTQ|Base|Judge|Research", re.I)
# Small models write illogical Arabic and wrong facts: never used, not even as automatic replacements.
SMALL_MODEL = re.compile(r"[-_ ](mini|nano|lite)\b|Next\b", re.I)


def small_model(name):
    """Fewer than 100 billion parameters in total (27B, 35B-A3B, 0.3B ...), or a mini/nano/lite build."""
    sizes = [float(x) for x in re.findall(r"(?<![A-Za-z\d.])(\d+(?:\.\d+)?)B\b", name)]
    return bool(SMALL_MODEL.search(name)) or (bool(sizes) and max(sizes) < 100)
IMG_MODEL = "Tongyi-MAI/Z-Image-Turbo"
STYLE = ("Vertical 9:16 Pixar-style 3D cartoon, soft cinematic lighting, vibrant warm colors, "
         "high detail, clean composition, no text, no letters, no watermark.")
# Faces and hair never change (that is how viewers recognise them); clothes change with the episode's event.
CHARS = {
    "kiki": "Kiki: a cheerful little girl about 7 years old, big curly dark-brown hair, big brown eyes",
    "zuzu": "Zuzu: a curious little boy about 7 years old, short spiky black hair, big round black glasses",
}
DEFAULT_OUTFITS = {
    "kiki": "bright yellow zip jacket over a white t-shirt, light denim shorts, white socks, mustard sneakers",
    "zuzu": "plain green t-shirt, brown shorts, white sneakers with blue details",
}
RIYADH = ZoneInfo("Asia/Riyadh")


def log(*a):
    print(datetime.datetime.now(RIYADH).strftime("%H:%M:%S"), *a, flush=True)


EVENTS, USAGE = [], {}


def now_iso():
    return datetime.datetime.now(RIYADH).isoformat(timespec="seconds")


def event(stage, source, ok, note=""):
    """One line per attempt: which source was tried for which stage, did it work, why not."""
    EVENTS.append({"t": now_iso(), "stage": stage, "source": source, "ok": bool(ok), "note": str(note)[:300]})


def use(provider, n=1):
    USAGE[provider] = USAGE.get(provider, 0) + n


def ms_req(method, path, body=None, extra=None, timeout=90):
    h = {"Authorization": f"Bearer {TOK}", "Content-Type": "application/json"}
    h.update(extra or {})
    data = json.dumps(body).encode() if body is not None else None
    req = urllib.request.Request(MS + path, data=data, headers=h, method=method)
    use("modelscope")
    if body and body.get("model"):
        use("modelscope:" + body["model"])
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return json.load(r)
    except urllib.error.HTTPError as e:
        if path.startswith("v1/chat"):  # the reason goes into the log, so a refused model shows why
            raise MsHTTPError(e.code, f"{e.reason} {e.read().decode('utf-8', 'replace')[:300]}") from e
        raise


# Writers for idea, story, review, fact check and meta: Gemini text models only (the small free ModelScope models
# invented facts and wrote stories nobody could follow; the owner banned them on 2026-12-23). ModelScope's chat models
# only turn the day's Google searches into background hooks. A Gemini model that answers 400/403/404/429 is skipped for
# the rest of the run.
TEXT_MODELS = [m.strip() for m in os.environ.get(
    "GEM_TEXT_MODELS", "gemini-3.8-flash,gemini-3.6-flash,gemini-flash-latest,gemini-3.5-flash-lite").split(",") if m.strip()]
GEM_TEXT_URL = "https://generativelanguage.googleapis.com/v1beta/models/{}:generateContent"
_GEM_SKIP = set()


def gem_text(model, prompt, temperature=0.8):
    key = os.environ.get("GEMINI_KEY")
    if not key:
        raise RuntimeError("GEMINI_KEY missing")
    body = {"contents": [{"role": "user", "parts": [{"text": prompt}]}],
            "generationConfig": {"temperature": temperature, "maxOutputTokens": 8192, "responseMimeType": "application/json"}}
    req = urllib.request.Request(GEM_TEXT_URL.format(model), data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json", "x-goog-api-key": key})
    use("gemini_text")
    use("gemini:" + model)
    try:
        j = json.load(urllib.request.urlopen(req, timeout=180))
    except urllib.error.HTTPError as e:
        raise RuntimeError(f"gemini HTTP {e.code}: {e.read().decode()[:200]}") from e
    parts = (((j.get("candidates") or [{}])[0].get("content") or {}).get("parts")) or []
    txt = "".join(x.get("text", "") for x in parts if not x.get("thought"))
    if not txt.strip():
        raise RuntimeError("gemini returned no text")
    return txt


# The daily Flash quota (20 calls a model) ran out before the evening episode, so its story was written by Flash-Lite
# (owner left the fix to Claude, 2026-12-30): the idea, the review and the meta now go to Flash-Lite first, and Flash is
# kept for the story itself and the fact check.
LIGHT_MODEL = os.environ.get("GEM_LIGHT_MODEL", "gemini-3.5-flash-lite")


def writers(light=False):
    chain = [("gemini", m) for m in TEXT_MODELS if m not in _GEM_SKIP]
    if light:
        chain = sorted(chain, key=lambda c: c[1] != LIGHT_MODEL)
    return chain


def dead_writer(src, model):
    """A Gemini model already refused in this run (the whole project once Google closes its free tier)."""
    return src == "gemini" and model in _GEM_SKIP


def write_text(src, model, prompt, temperature=0.8, max_tokens=2500):
    """Every writer is a Gemini text model (src is always "gemini"; max_tokens is fixed inside gem_text). Google's
    "high demand" answers (500/502/503/504) are tried again twice, 15 then 30 seconds later, before giving up."""
    if src != "gemini":
        raise ValueError(f"only Gemini writes episodes, not {src}")
    for attempt in range(3):
        try:
            return gem_text(model, prompt, temperature)
        except RuntimeError as e:
            if re.search(r"HTTP (500|502|503|504)", str(e)) and attempt < 2:
                log("gemini busy:", model, f"trying again in {15 * (attempt + 1)}s")
                time.sleep(15 * (attempt + 1))
                continue
            if re.search(r"HTTP (400|403|404|429)", str(e)):
                _GEM_SKIP.add(model)
            if re.search(r"free tier is not available|PERMISSION_DENIED|API_KEY_INVALID", str(e)):
                _GEM_SKIP.update(TEXT_MODELS)        # project-wide: no other Gemini model will answer either
            raise


class MsHTTPError(RuntimeError):
    def __init__(self, code, text):
        super().__init__(f"HTTP Error {code}: {text}")
        self.code = code


# How each ModelScope model accepts a chat request, learned in this run: "nothink" (thinking switched off, the fastest),
# "plain" (no thinking switch: some big models reject it or only think), "stream" (models that answer only by stream).
_MS_MODE = {}


def ms_chat(model, prompt, temperature, max_tokens):
    last = None
    for mode in ([_MS_MODE[model]] if model in _MS_MODE else ["nothink", "plain", "stream"]):
        body = {"model": model, "temperature": temperature, "messages": [{"role": "user", "content": prompt}],
                "max_tokens": max_tokens if mode == "nothink" else max(4 * max_tokens, 8000)}
        if mode == "nothink":
            body["enable_thinking"] = False
        try:
            txt = ms_stream(body) if mode == "stream" else (ms_req("POST", "v1/chat/completions", body, timeout=240)
                                                            ["choices"][0]["message"].get("content") or "")
        except MsHTTPError as e:
            if e.code != 400 or "no provider" in str(e):
                raise
            last = e
            log(f"{model} refused mode {mode}: {str(e)[:220]}")
            continue
        txt = re.sub(r"<think>.*?</think>", "", txt, flags=re.S).strip()
        if not txt:
            raise RuntimeError(f"{model} returned no text ({mode})")
        _MS_MODE[model] = mode
        return txt
    raise last


def ms_stream(body, timeout=300):
    """Server-sent events: joins the answer pieces, leaves out the model's reasoning."""
    body = dict(body, stream=True)
    req = urllib.request.Request(MS + "v1/chat/completions", data=json.dumps(body).encode(), method="POST",
                                 headers={"Authorization": f"Bearer {TOK}", "Content-Type": "application/json"})
    use("modelscope")
    use("modelscope:" + body["model"])
    out = []
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            for raw in r:
                line = raw.decode("utf-8", "replace").strip()
                if not line.startswith("data:"):
                    continue
                data = line[5:].strip()
                if data == "[DONE]":
                    break
                try:
                    ch = (json.loads(data).get("choices") or [{}])[0]
                except ValueError:
                    continue
                piece = (ch.get("delta") or {}).get("content") or ""
                if piece:
                    out.append(piece)
    except urllib.error.HTTPError as e:
        raise MsHTTPError(e.code, e.read().decode("utf-8", "replace")[:300]) from e
    return "".join(out)


def wiki_text(title, limit=6000):
    """Plain text of an English Wikipedia article (raw wikitext through index.php, cleaned), for grounding facts."""
    url = "https://en.wikipedia.org/w/index.php?title=" + urllib.parse.quote(title.replace(" ", "_")) + "&action=raw"
    raw = ""
    for k in range(3):
        try:
            raw = urllib.request.urlopen(urllib.request.Request(
                url, headers={"User-Agent": "zk-short/1.0 (lumaa.nuqtah@gmail.com)"}), timeout=30).read().decode("utf-8", "replace")
            break
        except Exception:  # noqa: BLE001 - retried, then the caller falls back
            if k == 2:
                raise
            time.sleep(8 * (k + 1))
    if raw.lstrip().upper().startswith("#REDIRECT"):
        m = re.search(r"\[\[([^\]|#]+)", raw)
        return wiki_text(m.group(1), limit) if m and m.group(1) != title else ""
    t = re.sub(r"<!--.*?-->", "", raw, flags=re.S)
    t = re.sub(r"<ref[^>/]*/>", "", t)
    t = re.sub(r"<ref[^>]*>.*?</ref>", "", t, flags=re.S)
    t = re.sub(r"\{\{(?:convert|cvt)\|([\d.,–-]+)\|(?:to\|[\d.,–-]+\|)?([^|}]+)[^{}]*\}\}", r"\1 \2", t, flags=re.I)
    for _ in range(8):
        t2 = re.sub(r"\{\{[^{}]*\}\}", "", t)
        t2 = re.sub(r"\{\|[^{}]*?\|\}", "", t2, flags=re.S)
        if t2 == t:
            break
        t = t2
    t = re.split(r"\n==\s*(?:See also|References|Notes|External links|Further reading|Sources|Bibliography|Citations|Gallery)\s*==", t)[0]
    t = re.sub(r"\[\[(?:File|Image|Category):[^\[\]]*(?:\[\[[^\]]*\]\][^\[\]]*)*\]\]", "", t, flags=re.I)
    t = re.sub(r"\[\[(?:[^\]|]*\|)?([^\]]+)\]\]", r"\1", t)
    t = re.sub(r"\[https?://\S+\s*([^\]]*)\]", r"\1", t)
    t = re.sub(r"<[^>]+>", "", t)
    t = re.sub(r"'{2,}", "", html.unescape(t))
    t = re.sub(r"^=+\s*(.*?)\s*=+\s*$", r"\n\1:", t, flags=re.M)
    t = "\n".join(x.strip() for x in t.splitlines() if x.strip() and not x.strip().startswith(("|", "!", "{", "}")))
    return t[:limit]


# ---------------------------------------------------------------- story
STORY_PROMPT = """اكتب حلقة شورتس قصيرة جداً لقناة يوتيوب «زوزو وكيكي» (أنيميشن عائلي يتابعه الأطفال والمراهقين والكبار).
الشخصيات: كيكي (بنت ذكية تعرف أسرار العالم والحكايات وتحب تدهش زوزو) وزوزو (ولد فضولي يلبس نظارة، يسأل عن كل شي ويندهش بصدق).
نوع الحلقة: {kind_name} — {kind_rules}
فكرة الحلقة: {idea}
الجمهور: {audience_rules}
الوقت والمناسبة: {calendar}
{formula_rule}الشروط:
- {hook_rule} بدون تحية ولا تمهيد ولا شرح، والمشاهد يفهم من أول ثانية وش الشي المدهش.
- {first_shot_rule}
- كل سطر يزيد شيء جديد أو يكشف طبقة أعمق أو يفتح سؤال، حتى ما يحس المشاهد إن الحلقة خلصت قبل النهاية.
- ممنوع المقالب والنكت المفتعلة والمواقف اللي ما لها منطق: الدهشة تجي من المعلومة أو الحكاية نفسها، وأي ضحكة تكون طبيعية من ردة فعل زوزو.
{tone_rules}
- {length_rule}
- آخر لقطة تختم بسؤال قصير للمشاهد يجاوب عليه في التعليقات.
- الكلام عربي فقط بدون أي حرف إنجليزي.
- اللهجة سعودية بيضاء طبيعية مثل كلام البيت، بدون فصحى ولا كلام كتب، وممنوع كلمات اللهجات الثانية مثل: هسه، دلوقتي، عايز، عاوز، إزاي، ليه، كده، ده، دي، بدي، شو، هيك، منيح، كتير، مش.
- بدون شتائم ولا كلمات جارحة (مثل غبي، حمار، أهبل).
- استخدم كلمات سعودية فقط: «وش» بدل «شو»، «كذا» بدل «هيك»، «زين» بدل «منيح»، «وش رأيك» أو «تتوقعون» بدل «تفتكرون».
- كل شخصية ترد على الثانية، ولا تسأل الشخصية وتجاوب نفسها في نفس السطر.
- أي شخص ثالث (الأم، الأب، الجدة، الأخ الصغير، المعلم، الملك، السارق) يُذكر بالكلام فقط ولا يظهر في الصور، أو يمثّل دوره زوزو أو كيكي. أما الحيوانات والكائنات والأشياء السحرية في الحكايات فتظهر في الصور عادي.
- لازم طفل سعودي عمره 8 سنين يفهم الحلقة من أول مرة يسمعها: أول سطر يقول بوضوح وش الموضوع، كل سطر جملة قصيرة كاملة المعنى بكلمات يومية، وكل سطر مربوط باللي قبله (سؤال ثم جواب ثم اكتشاف)، والنهاية واضحة.
- أي اسم غريب (كائن أو مكان أو شي) ينقال باسمه العربي المعروف، ويتعرّف أول ما ينذكر بكلمتين أو ثلاث (مثل: «الفينيق، الطائر الأسطوري»)، وما يكون في الحلقة أكثر من اسم غريب واحد.
- مكان الحلقة (setting) هو عالم الموضوع نفسه، اللي يعيش فيه أو ينصنع فيه أو يصير فيه (البحر للسمكة، الغابة للبومة، الجبل للصقر، المصنع لكيف يُصنع، الفضاء للنجوم، عالم الحكاية للحكاية)، وزوزو وكيكي يزورونه، عشان كل حلقة تبان مختلفة من أول نظرة. الكشتة أو البيت يكونون المكان بس إذا الموضوع نفسه عن الشتاء أو الكشتة أو البيت.
- الحياة السعودية تظهر في الكلام بشكل طبيعي حسب الوقت (الكشتة، القهوة والتمر، المطر، البحر...) إذا كانت تناسب الموضوع. الحكاية أو الأسطورة من ثقافة ثانية تنحكى في عالمها وزمانها.
- النار جزء من حياتنا في الشتاء (شبّة الكشتة، الدلة على الجمر، المدفأة)، تُذكر في الكلام عادي، والكبار هم اللي يشعلونها ويتعاملون معها، وزوزو وكيكي بعيد عنها: ما يشعلونها ولا يلعبون فيها ولا يلمسونها. في وصف المكان والمشاهد بالإنجليزية لا تحط النار جنب الطفلين؛ النار صغيرة وبعيدة جنب الخيمة.
- المحتوى آمن تماماً ولا يتأذى منه أحد إذا قلده طفل: ممنوع الكهرباء والأدوية والكريمات والبهارات على الجسم والسكاكين والسلاح والأماكن العالية والخنق والضرب وأكل شيء مضر، وممنوع إيذاء الحيوانات أو تخريب الأغراض أو التخويف القاسي.
- ممنوع السخرية من الدين أو الوطن أو العلم السعودي أو الأشكال أو الأصول أو الإعاقة، وممنوع أي كلام غير لائق للعائلة.
- أي معلومة تُذكر لازم تكون صحيحة 100% ومذكورة في المصادر، وممنوع الأرقام الدقيقة إلا المشهورة والمؤكدة.
- بدون أي ذكر لعدد الحلقات أو جدول النشر أو كلمة «شورتس»، وبدون أسماء ماركات أو ألعاب تجارية (إلا في حلقة لعبة الترند: اسم لعبتها بس، بالكلام مو في الصور).
- حدد مكان واحد مناسب للحلقة كلها (setting) بالإنجليزية بتفاصيل خلفية غنية.
- لكل لقطة وصف مشهد بالإنجليزية (scene) يذكر حركة الشخصيتين وتعابير وجوههم والأغراض المستخدمة، بدون أي نص مكتوب في الصورة، وبدون وصف ملابسهم (الملابس تنكتب مرة وحدة في outfits).
- اختر لبس كل شخصية بالإنجليزية (outfits) يناسب الحدث والمكان والوقت، ويبقى نفس اللبس في كل اللقطات:
  العيد: لبس العيد الجديد (زوزو ثوب أبيض وشماغ أحمر صغير أو طاقية، كيكي فستان عيد محتشم بألوان مبهجة).
  اليوم الوطني ويوم التأسيس ويوم العلم: ألوان أخضر وأبيض، أو لبس تراثي سعودي (زوزو ثوب وشماغ وبشت صغير، كيكي ثوب تراثي مطرز)، بدون علم أو شعار مطبوع على اللبس.
  رمضان: لبس بيت مريح ومحتشم، أو ثوب وجلابية وقت الفطور والسحور.
  المدرسة: زي مدرسي سعودي (زوزو ثوب أبيض وشنطة، كيكي مريول مدرسي).
  الشتاء والكشتة: جاكيت وهودي وفروة صغيرة وشال. الصيف والبحر: لبس صيفي خفيف ومحتشم وكاب.
  المناسبات والعزايم: ثوب نظيف لزوزو وفستان مرتب لكيكي. البيت العادي: لبس البيت المريح.
  الحكايات: لبس دور كل واحد في الحكاية (مثل ملك بتاج وعباءة، بحّار، صياد، تاجر، مستكشف، ساحر طيب، فارس بدون سلاح) محتشم ومناسب لعالم الحكاية.
  إذا ما فيه حدث معيّن استخدم لبسهم المعتاد: كيكي جاكيت أصفر وتيشيرت أبيض وشورت جينز، وزوزو تيشيرت أخضر وشورت بني.
  اللبس دايماً محتشم ومناسب لطفل سعودي، بدون كتابة أو شعارات أو ماركات أو سلاح.
أعد JSON فقط بهذا الشكل بدون أي شرح:
{{"title": "{title_rule}", "setting": "English setting description", "outfits": {{"kiki": "English outfit description", "zuzu": "English outfit description"}}, "punch": رقم اللقطة اللي فيها القفلة أو الذروة, "reaction": "laugh أو shock أو idea أو spooky حسب نوع القفلة أو الذروة", "shots": [{{"speaker": "kiki" أو "zuzu", "line": "الكلام", "scene": "English scene description"}}]}}"""

REVIEW_PROMPT = """أنت محرر ومدقق لقناة أنيميشن سعودية عائلية «زوزو وكيكي» (معلومات مدهشة وحكايات وأساطير). راجع هذه الحلقة:
{story}
{reference}1) الهوك: اكتب 5 بدايات بديلة لسطر اللقطة الأولى (نفس المتكلم، كل وحدة من 5 إلى 11 كلمة)، كل وحدة تخلي اللي يقلّب الشورتس يوقف في أول ثانية: أغرب جزء في المعلومة أو الحكاية، أو سؤال محيّر، أو خبر صادم، بدون حرق الجواب كامل. إذا الحلقة لغز: اسم الجواب ممنوع في العنوان والبدايات وكل سطر قبل الأخير، ووصف المشاهد قبل آخر لقطة ما يبين الجواب. {hook_keep}قيّم البداية الأصلية والخمس من 10 بصرامة، واختر الأقوى وحطها سطر اللقطة الأولى، وإذا لزم عدّل وصف مشهدها (scene) بالإنجليزية بحيث يظهر الشي المدهش نفسه كبير وواضح ووسط حركة.
2) المنطق: إذا فيه شي غير منطقي أو مفتعل أو قفلة ما لها معنى أو سطر حشو، صححه بحيث تصير الحلقة مفهومة ومشدودة وتستاهل المشاهدة لآخرها.
3) الدقة: أي معلومة غير صحيحة أو مشكوك فيها بدّلها بمعلومة صحيحة 100%{ref_rule}، وممنوع الأرقام الدقيقة إلا المشهورة والمؤكدة.
4) اللغة: صحح الإملاء والنحو، واستبدل أي كلمة غير سعودية (مثل شو، هيك، منيح، هسه، دلوقتي، عايز، ليه، كده، مش) بمقابلها السعودي، واحذف أي شتيمة أو كلمة جارحة، واحذف أي حرف إنجليزي من الكلام والعنوان.
5) الأمان: إذا فيها شي ممكن يؤذي أحد لو قلده طفل (طفل يشعل النار أو يلعب فيها أو يلمسها، كهرباء، أدوية، سكاكين، أماكن عالية، ضرب، أكل مضر، إيذاء حيوان، تخريب) بدّله بشي آمن بنفس الفكرة. النار نفسها في الكشتة والسمر والدلة مسموحة ما دام الكبار هم اللي يتعاملون معها.
6) لا تغيّر عدد اللقطات ولا المتكلم في كل لقطة، وخل طول كل سطر من 5 إلى 12 كلمة، ولا تحوّلها لكلام وعظي.
7) اسم البنت «كيكي» واسم الولد «زوزو» بهذا الإملاء بالضبط.
9) الفهم: اقرأ الحلقة كأنك طفل سعودي عمره 8 سنين يسمعها مرة وحدة. إذا فيه سطر مو مفهوم أو مقطوع عن اللي قبله، أو اسم غريب ما انشرح، أو أكثر من اسم غريب، أو حكاية من ثقافة ثانية مخلوطة بالكشتة أو البيت السعودي بدون معنى، أو العنوان ما يوضح الموضوع، أعد كتابة هذي السطور والعنوان بكلام أوضح وأبسط بنفس الطول، والعنوان يبقى على نفس صيغته.
8) العقيدة والعادات: إذا فيها أي كلام يخالف عقيدتنا الإسلامية أو عادات المجتمع السعودي وقيمه، مثل: إن البشر أصلهم حيوان أو إن جد البشر غير آدم عليه السلام، السحر أو التنجيم أو الأبراج على إنها حقيقة، الاحتفال بأعياد غير أعيادنا (الكريسماس، الهالوين، عيد الحب)، الخمر أو الخنزير، العلاقات العاطفية، قلة احترام الوالدين والكبار، أو الاستهزاء بشي من الدين، لا تصلحها: اكتب سبب الرفض باختصار بالعربي في حقل "reject"، والحلقة كلها تنكتب من جديد. الحكايات والأساطير مسموحة ما دام واضح إنها حكاية وخيال، بدون تعظيم آلهة أو تصويرها حقيقة. ارفض فقط إذا المخالفة واضحة، وإذا ما فيها شي من هذا خل "reject" فاضي "".
أعد JSON فقط بنفس شكل الحلقة تماماً، مع ثلاثة حقول زيادة: "hooks": [{{"line": "البداية", "score": رقم من 10}}] (الأصلية أولاً ثم الخمس)، و"hook_pick": رقم البداية المختارة في القائمة يبدأ من 0، و"reject": "" أو سبب الرفض."""

# Keeps the reviewer's five alternative first lines of the same kind as the chosen opening.
HOOK_KEEP = {"life": "البداية المطلوبة من نوع «مشهد من يوم المشاهد مع رقم صحيح ثم مفاجأة»، فخل البدايات الخمس من نفس النوع. "}

FACT_PROMPT = """أنت مدقق معلومات صارم لقناة أنيميشن عائلية يتابعها أطفال. هذي حلقة معلومات جاهزة للنشر:
{story}
{reference}{heritage}افحص العنوان وكل سطر بصرامة:
1) أي معلومة عن العالم الحقيقي (صفة، رقم، عمر، حجم، سبب، مقارنة، مكان، مادة) لازم تكون صحيحة 100%{ref_rule}.
2) ممنوع المبالغة والتعميم: كلمات مثل «الوحيد»، «أبداً»، «مستحيل»، «كل»، «أقدم من»، «أكبر شي في العالم» مرفوضة إذا الحقيقة أو المصدر ما يقولها بنفس القوة.
3) الوصف لازم يكون دقيق: ممنوع تصوير الشي بشكل غلط (مثل مادة تنقال إنها قطع وهي ذرات، أو حيوان بصفة مو فيه).
4) الحلقة كلها لازم تكون مفهومة ومترابطة: كل سطر له معنى واضح، والأحداث مربوطة ببعض، والنهاية مفهومة.
إذا كل شي صحيح ودقيق ومفهوم خل "ok" true و"problems" فاضية. وإذا فيه ولا مشكلة وحدة خل "ok" false.
أعد JSON فقط بهذا الشكل بدون أي شرح:
{{"ok": true أو false, "problems": [{{"line": رقم السطر يبدأ من 0 أو -1 للعنوان, "why": "المشكلة بالعربي باختصار"}}]}}"""


def fact_check(st, plan, writer):
    """A second Gemini model (not the one that wrote the story) checks the title and every line of an information
    episode (fact, riddle, how-it-is-made) against its Wikipedia article. Tales, legends and proverbs are not checked
    (owner's order 2026-12-23: the checker kept contradicting itself on them); they only pass the creed and customs
    review. Returns (model, problems); raises when no Gemini model can do the check, so an unchecked fact is never used."""
    ref = (plan.get("reference") or "").strip()
    if ref:
        reference = f"هذا النص الموسوعي اللي أخذنا منه المعلومة (بالإنجليزي):\n{ref[:6000]}\n"
        ref_rule = " وموجودة في النص الموسوعي فوق، وأي معلومة مو موجودة فيه مرفوضة حتى لو تبدو صحيحة"
    else:
        reference, ref_rule = "", " ومشهورة ومؤكدة في الموسوعات"
    show = {"title": st.get("title", ""), "lines": [{"n": i, "speaker": NAME_AR.get(x["speaker"], x["speaker"]), "line": x["line"]}
                                                    for i, x in enumerate(st["shots"])]}
    old = (plan.get("heritage") or "").strip()
    heritage = (f"وهذا وصف من كتاب تراثي قديم. السطر اللي ينسب كلام للقدماء («قالوا زمان»، «في كتاب…») يكفي إنه موجود "
                f"في هذا الوصف، بشرط إن الحلقة بعده تقول بوضوح وش يقول العلم اليوم من النص الموسوعي:\n{old[:900]}\n") if old else ""
    prompt = FACT_PROMPT.format(story=json.dumps(show, ensure_ascii=False), reference=reference, ref_rule=ref_rule,
                                heritage=heritage)
    order = [m for m in TEXT_MODELS if m != writer] + [m for m in TEXT_MODELS if m == writer]
    last = "no Gemini model"
    for model in order:
        if model in _GEM_SKIP:
            continue
        try:
            txt = write_text("gemini", model, prompt, temperature=0.1)
            m = re.search(r"\{.*\}", txt, flags=re.S)
            d = json.loads(m.group(0)) if m else {}
            if not isinstance(d.get("ok"), bool):
                raise ValueError("fact check gave no verdict")
            probs = [p for p in (d.get("problems") or []) if isinstance(p, dict) and str(p.get("why") or "").strip()]
            if not d["ok"] and not probs:
                probs = [{"line": -1, "why": "المدقق رفض الحلقة بدون سبب واضح"}]
            return model, ([] if d["ok"] and not probs else probs)
        except Exception as e:  # noqa: BLE001 - the next Gemini model checks instead
            last = f"{model}: {e}"
            event("factcheck", model, False, e)
            log("fact check fail", last[:200])
    raise RuntimeError(f"fact check unavailable: {last}")


from library import (FACT_ANGLES, GAME_ANGLES, MAKE_ANGLES, RIDDLE_ANGLES, STORY_POOLS, TALE_ANGLES,  # noqa: E402
                     TRUEFALSE_ANGLES, load_pool)

FACT_TONE = ("- الدهشة هي الأساس: السر ينكشف طبقة طبقة، كل سطر يخلي المشاهد يقول «معقولة؟!»، وأقوى جزء في اللقطة قبل الأخيرة، "
             "والكلام بسيط ومفهوم للطفل والكبير.")
STORY_TONE = ("- التشويق هو الأساس: الحكاية لها مشكلة من أول سطر، وكل سطر يكشف شي جديد، والذروة (الاكتشاف أو الحل أو المفاجأة) "
              "في اللقطة قبل الأخيرة أو الأخيرة. النهاية طبيعية حسب الحكاية: مفرحة أو مدهشة أو فيها حكمة أو مضحكة، وما يلزم تكون مضحكة.")
MAKE_TONE = ("- الدهشة هي الأساس: كل سطر خطوة حقيقية من صنع الشي تفاجئ المشاهد، بالترتيب الصحيح، "
             "والقفلة في اللقطة الأخيرة: الشي يوصل جاهز مع سؤال للمشاهدين.")
TRUEFALSE_TONE = ("- التشويق هو الأساس: المشاهد يخمن مع زوزو، والحقيقة تنكشف طبقة طبقة بالدليل، وأقوى جزء فيها آخر سطر، "
                  "والمعلومة الشائعة تنقال دايماً على إنها «كثير يقولون» مو على إنها حقيقة.")
RIDDLE_TONE = ("- التشويق هو الأساس: كل تلميحة صحيحة وتقرّب من الجواب وتخلي المشاهد يخمن معهم، والجواب ما ينقال ولا ينرسم قبل "
               "آخر لقطة، ولما ينكشف يكون «آها!» واضحة.")
TONES = {"fact": FACT_TONE, "story": STORY_TONE, "make": MAKE_TONE, "riddle": RIDDLE_TONE, "truefalse": TRUEFALSE_TONE,
         "game": FACT_TONE}
# Length per kind: shots, total words and the seconds they make (a tale needs a little more room).
LENGTHS = {"fact": (5, 6, 36, 52, 25), "make": (5, 6, 38, 56, 28), "story": (6, 7, 46, 66, 35), "riddle": (6, 7, 40, 58, 30),
           "truefalse": (5, 6, 38, 56, 28), "game": (5, 6, 38, 56, 28)}
# Episodes about the real world: checked line by line against their Wikipedia article (tales are not).
INFO_KINDS = ("fact", "riddle", "make", "truefalse", "game")

# ---------------------------------------------------------------- ideas: kind mix, Saudi calendar, no-repeat history
# Shares of the episode kinds (owner 2026-12-23: riddles, legends and facts, facts mostly animals, cats and nature;
# 2026-12-24: "how it is made" back at its old share of 20; 2026-12-27: "true or false" added). A share of 0 is off.
# 2026-12-30 (owner: no more riddles, only episodes that hit): the channel becomes an animal channel. In the studio numbers
# the animal episodes reached 800-1,230 views and the others (an engine, space food, fire, a lentil) 4-13, so: amazing
# animal facts 70, animal true-or-false 20, animal fables 10; riddles and "how it is made" off; game trends on their own. Learned shares from data/weights.json
# replace these only when the dashboard learns every kind that is on.
KINDS = {
    "fact": ("سر ومعلومة مدهشة", 70, "حلقة عن حقيقة مدهشة وصحيحة 100% عن الموضوع المحدد تحت: زوزو يسأل أو يندهش، وكيكي تكشف السر "
             "طبقة طبقة بكلام بسيط، وكل سطر يزيد الدهشة. الحقيقة المختارة تدهش طفل عمره 10 سنين وتنرسم في الصورة (شكل أو قدرة "
             "أو حركة أو رقم قياسي)، والشي يُذكر باسمه العربي المشهور اللي يعرفه الناس. ممنوع مواضيع التزاوج والتكاثر والولادة والموت "
             "والافتراس الدموي والأمراض، وممنوع المقالب والرهانات والنكت المفتعلة؛ الدهشة من الحقيقة نفسها."),
    "riddle": ("لغز", 0, "حلقة لغز: كيكي تطرح على زوزو لغز جوابه الموضوع المحدد تحت (حيوان أو شي من الطبيعة) بدون ما تقول اسمه. "
               "كل سطر تلميحة صحيحة 100% من النص الموسوعي عنه (شكله، أكله، بيته، حركته، صوته، أغرب صفة فيه)، من الأصعب للأسهل، "
               "وزوزو يخمن مرة أو مرتين غلط بشكل لطيف ومنطقي. السطر قبل الأخير يسأل المشاهدين: عرفتوه؟ والسطر الأخير يكشف الجواب "
               "باسمه العربي المشهور مع أدهش معلومة فيه. اسم الجواب ممنوع في العنوان وفي كل سطر قبل الأخير، وممنوع يظهر في الصور قبل "
               "آخر لقطة: الصور قبلها تبين زوزو وكيكي يفكرون مع تلميحة غامضة (ظل، أثر، بيته، أكله)، وآخر صورة تبينه كبير وواضح."),
    "story": ("حكاية", 10, "حكاية كاملة في نفس الحلقة: حكاية خيالية، أو حكاية عالمية معروفة، أو أسطورة، أو حكاية عربية "
              "(جحا، كليلة ودمنة، ألف ليلة وليلة، قصص الأمثال): أساطير وحكايات شعبية، عجائب البحار والجزر والسفن، "
              "أشياء جامدة تتكلم أو تتحرك، حيوانات وكائنات سحرية (مثل الدجاجة اللي تبيض ذهب، السمكة اللي تحقق الأمنيات، المصباح، "
              "البساط الطاير)، كنوز ومغارات وممالك خيالية. زوزو وكيكي أبطالها ويمثّلون أدوارها بلبس الحكاية. "
              "أول سطر هو أقوى لحظة مشوّقة من داخل الحكاية نفسها (مفاجأة أو سر أو خطر خيالي)، ثم تتصاعد، "
              "والذروة والنهاية في نفس الحلقة (اكتشاف أو حل أو مفاجأة أو حكمة)، وما يلزم تكون مضحكة. "
              "كل حكاية جديدة بعالمها ومخلوقاتها، بدون عنف ولا دم ولا رعب، وشخصياتها من الحكاية نفسها أو خيالية، بدون أشخاص حقيقيين."),
    "truefalse": ("صح ولا غلط", 20, "حلقة صح ولا غلط: كيكي تقول لزوزو معلومة يصدقها كثير من الناس (من النص تحت) وتسأله «صح ولا "
                  "غلط؟». زوزو يجاوب بثقة، والسطر الثاني أو الثالث يسأل المشاهدين: صح ولا غلط؟ اكتبوها بالتعليقات. بعدها كيكي "
                  "تكشف الحقيقة الصحيحة من النص بكلام بسيط، والسطر الأخير أدهش جزء فيها. المعلومة الشائعة الغلط تنقال على "
                  "إنها «كثير يقولون» وما تنرسم كأنها صحيحة، وممنوع أي معلومة مو موجودة في النص."),
    "game": ("لعبة الترند", 0, "حلقة لعبة الترند: زوزو وكيكي يتكلمون عن لعبة عليها ترند الحين (اسمها في النص تحت): وش هي، "
             "وليش الناس يحبونها، ومعلومة مدهشة عنها من النص الموسوعي. اسم اللعبة ينقال عادي. ممنوع أي معلومة مو موجودة في "
             "النص، وممنوع مدح الشراء داخل اللعبة. في وصف المشاهد بالإنجليزي: زوزو وكيكي يلعبون بيد تحكم أو جهاز لوحي "
             "وشاشة ملونة تضوي، أو داخل عالم ألعاب ملون من خيالنا، بدون أي اسم لعبة أو شخصية أو شعار حقيقي."),
    "make": ("كيف يُصنع", 0, "حلقة عن كيف يُصنع شي نعرفه، بقصة ممتعة: زوزو وكيكي يزورون المزرعة أو المصنع أو الورشة ويتبعون رحلة الشي "
             "خطوة خطوة لين يوصل جاهز. كل خطوة معلومة صحيحة ومعروفة ومبسطة، بالترتيب الحقيقي، بدون أرقام دقيقة إلا المشهورة. "
             "هم يتفرجون ويسألون فقط: ما يشغّلون الآلات ولا يجربون الصنع بالبيت. الحرارة اسمها «الفرن الكبير في المصنع» "
             "بدون ذكر النار. العمال يُذكرون بالكلام فقط. أول سطر أغرب أو أدهش خطوة في الرحلة."),
}
OCCASION_KIND = ("مناسبة", 0, "حلقة عن المناسبة المذكورة في الوقت والمناسبة: حقيقة مدهشة وصحيحة عنها أو حكاية قصيرة من روحها، "
                 "بروح العائلة السعودية (العيدية، اللبس الجديد، الحلويات، التجمعات، الأخضر والفخر بالوطن)، "
                 "والشعائر الدينية والعلم السعودي يُحترمون ولا يُمزح عليهم.")
CUSTOM_KIND = ("موضوع مختار", 0, "حلقة عن الموضوع اللي اختاره صاحب القناة: سر أو حقيقة مدهشة وصحيحة 100%، أو حكاية إذا الموضوع حكاية.")
AUDIENCE = {
    "kids": "الأطفال الصغار: جمل قصيرة وبسيطة وكلمات سهلة، ودهشة واضحة ومباشرة.",
    "teens": "المراهقين: كلام شبابي سعودي سريع وحيوي (مثل: مرة، يا شيخ، كفو، أبد، عاد، قسم)، ومعلومات وحكايات تبهر.",
    "all": "العائلة كلها: دهشة يفهمها الصغير والكبير، بدون كلمات صعبة ولا تلميحات للكبار.",
}

# Saudi school calendar 1448 (2026-2027) from the Ministry of Education calendar; later years use the usual pattern.
SCHOOL_1448 = [
    ("2026-08-23", "2026-08-29", "أول أسبوع في المدارس بعد الإجازة الصيفية"),
    ("2026-09-23", "2026-09-26", "إجازة اليوم الوطني"),
    ("2026-11-20", "2026-11-28", "إجازة الخريف"),
    ("2027-01-08", "2027-01-16", "إجازة منتصف العام"),
    ("2027-01-17", "2027-01-21", "أول أسبوع في الفصل الدراسي الثاني"),
    ("2027-02-19", "2027-02-22", "إجازة يوم التأسيس"),
    ("2027-02-26", "2027-03-13", "إجازة عيد الفطر"),
    ("2027-05-07", "2027-05-22", "إجازة عيد الأضحى"),
    ("2027-06-25", "2027-08-21", "الإجازة الصيفية"),
]
# What Saudi families live and talk about in each month: the writers use it naturally in scenes and talk.
SEASONS = {
    12: "الشتاء والمربعانية (أبرد أيام السنة): الكشتات في البر وشبّة النار والسمر حولها، القهوة السعودية بالدلة على الجمر "
        "مع التمر، الحليب بالزنجبيل والكرك والسحلب، الفروة والشماغ الأحمر، المطر وريحة الأرض بعده",
    1: "عز الشتاء (المربعانية ثم الشبط): برد قارص بالليل، الكشتات وشبّة النار والسمر، القهوة والتمر والحليب بالزنجبيل، "
       "الفروة، الأمطار والسيول، وأول طلوع الفقع في البر",
    2: "آخر الشتاء: جو حلو بالنهار وبرد بالليل، طلعات البر والربيع والخزامى، الفقع، الشواء والقهوة في البر",
    3: "الربيع: البر أخضر والكشتات والتخييم، أمطار وغبار أحياناً، الخزامى والنفل",
    4: "آخر الربيع: الجو يبدأ يحر، آخر الطلعات البرية والجلسات في الحوش بالليل",
    5: "بداية الصيف: الحر يشتد، الاختبارات، الجلسات الليلية والمكيفات",
    6: "الصيف: حر شديد ومكيفات، الإجازة والسفر، البحر في جدة والشرقية، المصايف في الطائف وأبها والباحة",
    7: "الصيف: حر شديد، الإجازة والمصايف في الطائف والجنوب، البحر، موسم الرطب",
    8: "آخر الصيف: حر ورطوبة، طلوع نجم سهيل وبشارة انكسار الحر، موسم الرطب والتمور، الاستعداد للمدارس",
    9: "نهاية الصيف وبداية الدراسة: الحر يخف شوي، صرام النخل وموسم التمور",
    10: "الخريف: الجو يبرد بالليل، أول الطلعات للبر، دخول الوسم وموسم الأمطار",
    11: "بداية البرد: الوسم والأمطار، أول الكشتات وشبّة النار بالليل، الفروة تطلع من الدولاب، القهوة والتمر",
}
WEEKDAYS_AR = ["الاثنين", "الثلاثاء", "الأربعاء", "الخميس", "الجمعة", "السبت", "الأحد"]


def _hijri(d):
    from hijridate import Gregorian
    h = Gregorian(d.year, d.month, d.day).to_hijri()
    return h.year, h.month, h.day


def day_events(d):
    """Occasions on one date: Hijri ones by the Umm al-Qura calendar, Saudi national days by fixed dates."""
    ev = []
    try:
        _, hm, hd = _hijri(d)
    except Exception:  # noqa: BLE001 - outside the Umm al-Qura table: Hijri occasions skipped, the rest still work
        hm = hd = 0
    if hm == 9:
        ev.append(("رمضان" + (" (العشر الأواخر)" if hd >= 21 else ""), False))
    if hm == 10 and hd <= 3:
        ev.append(("عيد الفطر", True))
    if hm == 12 and 8 <= hd <= 12:
        ev.append(("موسم الحج", False))
    if hm == 12 and hd == 9:
        ev.append(("يوم عرفة", True))
    if hm == 12 and 10 <= hd <= 13:
        ev.append(("عيد الأضحى", True))
    if hm == 1 and hd == 1:
        ev.append(("بداية السنة الهجرية", False))
    fixed = {(2, 22): "يوم التأسيس السعودي", (3, 11): "يوم العلم السعودي", (9, 23): "اليوم الوطني السعودي"}
    if (d.month, d.day) in fixed:
        ev.append((fixed[(d.month, d.day)], True))
    return ev


def school_status(d):
    iso = d.isoformat()
    if "2026-08-23" <= iso <= "2027-08-21":
        for a, b, name in SCHOOL_1448:
            if a <= iso <= b:
                return name
        return "أيام دراسة"
    # other years: the usual Saudi pattern (summer from late June, school back in the last third of August)
    if (d.month == 6 and d.day >= 25) or d.month == 7 or (d.month == 8 and d.day < 20):
        return "الإجازة الصيفية"
    if d.month == 8 and d.day >= 20:
        return "العودة للمدارس"
    return "أيام دراسة"


def saudi_calendar(now=None):
    now = now or datetime.datetime.now(RIYADH)
    d = now.date()
    today = day_events(d)
    soon = []
    for k in range(1, 8):
        for name, major in day_events(d + datetime.timedelta(days=k)):
            if major and name not in [n for n, _ in today] and name not in [n for n, _ in soon]:
                soon.append((name, k))
    try:
        hy, hm, hd = _hijri(d)
        hijri = f"{hd}/{hm}/{hy}هـ"
    except Exception:  # noqa: BLE001
        hijri = ""
    wd = WEEKDAYS_AR[d.weekday()]
    weekend = "نهاية الأسبوع" if d.weekday() in (4, 5) else ("ليلة الويكند" if d.weekday() == 3 else "")
    hour = now.hour
    part = "الصباح" if hour < 12 else "الظهر" if hour < 15 else "العصر" if hour < 18 else "المساء"
    return {"date": d.isoformat(), "hijri": hijri, "weekday": wd, "weekend": weekend, "daypart": part,
            "season": SEASONS[d.month], "school": school_status(d),
            "today": [n for n, _ in today], "major_today": [n for n, m in today if m], "soon": soon}


def calendar_line(cal):
    parts = [f"اليوم {cal['weekday']} {cal['date']} ({cal['hijri']})" if cal["hijri"] else f"اليوم {cal['weekday']} {cal['date']}",
             f"وقت النشر {cal['daypart']}", cal["season"], f"المدارس: {cal['school']}"]
    if cal["weekend"]:
        parts.append(cal["weekend"])
    if cal["today"]:
        parts.append("مناسبة اليوم: " + "، ".join(cal["today"]))
    if cal["soon"]:
        parts.append("قريباً: " + "، ".join(f"{n} " + ("بكرة" if k == 1 else "بعد يومين" if k == 2 else f"بعد {k} أيام")
                                         for n, k in cal["soon"]))
    return "، ".join(parts) + "."


_AR_NORM = str.maketrans({"أ": "ا", "إ": "ا", "آ": "ا", "ة": "ه", "ى": "ي", "ؤ": "و", "ئ": "ي"})


def norm_ar(s):
    s = re.sub(r"[\u064B-\u0652\u0640]", "", str(s)).translate(_AR_NORM)
    return " ".join(re.sub(r"[^\w\s]", " ", s).split())


# Hard safety gate: an idea or a script that mentions any of these is thrown away and written again, whatever the models say.
# Fire itself (a winter kashta, the coffee pot on the embers) is part of Saudi life and allowed; what stays out are the
# acts a child could copy and get hurt by: lighting it, burning, blazes, lighters, matches, gas.
DANGER_AR = re.compile(r"(^|\s)(ال|بال|لل|وال|فال)?(غاز|فيش|مقبس|سيخ|اسياخ|دوا|دواء|ادويه|حبوب)(\s|$)|"
                       r"حريق|كبريت|ولاع|ولع|يحرق|احترق|انحرق|حرق|كهرب|سكين|سكاكين|مبيد|كلور|مفرقع|طراطيع|"
                       r"اختنق|خنق|الالعاب الناريه|تدخين|سيجار|دخان|اغماء|انتحار")
DANGER_EN = re.compile(r"\b(burn|burnt|lighter|matches|knife|"
                       r"knives|electric|electricity|socket|outlet|pill|pills|medicine|gas stove|firework|fireworks|skewer)\b", re.I)


# Words from other dialects or insults: a script that keeps any of them after review is written again.
NOT_SAUDI = re.compile(r"(^|\s)(و|ف)?(هسه|هسع|هلا?ق|هلأ|دلوقتي|عايز|عايزه|عاوز|عاوزه|ازاي|ليه|كده|كدا|بدي|بدك|شو|هيك|منيح|كتير|"
                       r"مش|بتاع|اوي|خلاص كده|يا بنتي|يا ابني|غبي|غبيه|حمار|حماره|اهبل|تافه)(\s|$)")


def not_saudi(text):
    m = NOT_SAUDI.search(norm_ar(text))
    return m.group(0).strip() if m else ""


def unsafe(text):
    # "ألغاز" (riddles) normalises to "الغاز" (gas): spell the riddle word another way before the gas check
    t = norm_ar(re.sub(r"(?<!\w)([وفبل]?)ألغاز", r"\1احاجي", str(text)))
    m = DANGER_AR.search(t) or DANGER_EN.search(str(text))
    return m.group(0).strip() if m else ""


def similarity(a, b):
    import difflib
    a, b = norm_ar(a), norm_ar(b)
    if not a or not b:
        return 0.0
    ta, tb = set(w for w in a.split() if len(w) > 2), set(w for w in b.split() if len(w) > 2)
    jac = len(ta & tb) / max(1, len(ta | tb))
    return max(difflib.SequenceMatcher(None, a, b).ratio(), jac)


HISTORY_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data", "history.jsonl")


def _utc(ts):
    """Any ISO time as UTC 'YYYY-MM-DDTHH:MM:SSZ', so file and release times sort together."""
    try:
        d = datetime.datetime.fromisoformat(str(ts).replace("Z", "+00:00"))
        if d.tzinfo is None:
            d = d.replace(tzinfo=RIYADH)
        return d.astimezone(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    except (TypeError, ValueError):
        return ""


def read_history_file():
    """The repo's own permanent list of every episode (data/history.jsonl, one line per episode, oldest first).
    It is a small text file inside this repo: no service, no quota, no limit on how far back it goes."""
    out = []
    if not os.path.exists(HISTORY_FILE):
        return out
    with open(HISTORY_FILE, encoding="utf-8") as f:
        for line in f:
            try:
                d = json.loads(line)
            except ValueError:
                continue
            if isinstance(d, dict) and str(d.get("tag", "")).startswith("ep-"):
                out.append({k: str(d.get(k) or "") for k in ("tag", "created", "title", "kind", "idea", "seed")})
    return out


def episode_history(max_pages=10):
    """Every past episode, newest first: the permanent list in data/history.jsonl plus the GitHub releases (each
    release body carries one hidden line <!--zk {...}--> with the episode's kind, idea and mix). GitHub only lists the
    newest 1000 releases, so the file is what keeps the repeat check complete after that."""
    repo, tok = os.environ.get("GITHUB_REPOSITORY", ""), os.environ.get("GH_TOKEN", "")
    out = []
    if repo:
        try:
            for page in range(1, max_pages + 1):
                req = urllib.request.Request(f"https://api.github.com/repos/{repo}/releases?per_page=100&page={page}",
                                             headers={"Accept": "application/vnd.github+json",
                                                      **({"Authorization": f"Bearer {tok}"} if tok else {})})
                data = json.loads(urllib.request.urlopen(req, timeout=60).read().decode())
                for r in data:
                    if not str(r.get("tag_name", "")).startswith("ep-"):
                        continue
                    m = re.search(r"<!--zk (\{.*?\})-->", r.get("body") or "", flags=re.S)
                    info = {}
                    if m:
                        try:
                            info = json.loads(m.group(1))
                        except ValueError:
                            info = {}
                    out.append({"tag": r["tag_name"], "title": r.get("name") or "", "kind": info.get("kind", ""),
                                "idea": info.get("idea", ""), "created": _utc(r.get("created_at", "")),
                                "seed": info.get("seed", "")})
                if len(data) < 100:
                    break
        except Exception as e:  # noqa: BLE001 - the permanent file still covers the history
            event("history", "releases", False, e)
    seen = {h["tag"] for h in out}
    out += [h for h in read_history_file() if h["tag"] not in seen]
    out.sort(key=lambda h: h.get("created") or "", reverse=True)
    return out


def log_history(folder):
    """After the release is made: rewrite data/history.jsonl with every known episode (the file, all releases GitHub
    still lists, and this episode), oldest first. The workflow commits it; nothing leaves the repo."""
    hist = {h["tag"]: h for h in episode_history()}
    tag = os.environ.get("TAG", "")
    st = _load_state(folder)
    if tag and tag not in hist:
        hist[tag] = {"tag": tag, "created": _utc(st.get("created", "")), "title": st.get("title", ""),
                     "kind": st.get("kind", ""), "idea": st.get("topic", ""), "seed": st.get("seed", "")}
    rows = sorted(hist.values(), key=lambda h: h.get("created") or "")
    os.makedirs(os.path.dirname(HISTORY_FILE), exist_ok=True)
    tmp = HISTORY_FILE + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        for h in rows:
            f.write(json.dumps({k: h.get(k, "") for k in ("tag", "created", "title", "kind", "idea", "seed")},
                               ensure_ascii=False) + "\n")
    os.replace(tmp, HISTORY_FILE)
    log("history file:", len(rows), "episodes")


def pick_kind(cal, rnd, recent=()):
    """recent: the kinds of the last episodes, newest first. No kind comes three times in a row (owner 2026-12-27, after
    five riddles in a row)."""
    if os.environ.get("TOPIC"):
        return "custom"
    if cal["major_today"] and rnd.random() < 0.67:
        return "occasion"
    if any(k <= 3 for _, k in cal["soon"]) and rnd.random() < 0.3:
        return "occasion"
    names = [n for n in KINDS if KINDS[n][1] > 0]
    recent = [k for k in recent if k]
    if len(recent) >= 2 and recent[0] == recent[1] and len([n for n in names if n != recent[0]]) >= 1:
        names = [n for n in names if n != recent[0]]
    learned = load_weights()
    if not all(n in learned for n in (n for n in KINDS if KINDS[n][1] > 0)):
        learned = {}                       # the dashboard does not know every kind yet: the shares above
    return rnd.choices(names, weights=[learned.get(n, KINDS[n][1]) for n in names])[0]


def load_weights(section="weights", allowed=None):
    """Shares learned from the channel's own numbers (data/weights.json, written by the dashboard): kinds under
    "weights", openings under "hooks"."""
    allowed = KINDS if allowed is None else allowed
    p = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data", "weights.json")
    try:
        w = json.load(open(p, encoding="utf-8")).get(section, {})
        return {k: float(v) for k, v in w.items() if k in allowed and float(v) > 0}
    except (OSError, ValueError, AttributeError, TypeError):
        return {}


def kind_info(kind):
    return {"occasion": OCCASION_KIND, "custom": CUSTOM_KIND}.get(kind) or KINDS[kind]


# Opening experiment: every episode gets one of five openings; the dashboard measures, per opening, the share of viewers
# who stayed past it (engaged views / views) and writes learned shares to data/weights.json ("hooks").
# "result" opens on the episode's own strongest moment (cut from the finished episode); the others open on their first line.
# Whatever the type, the reviewer then writes five more first lines, scores all six and keeps the strongest.
# "life" (owner 2026-12-24, from the Murph study): the first line puts the viewer in a moment of his own day with a true
# number, the next line flips it. It gets the biggest share until the dashboard has learned all five.
HOOKS = {
    "life": ("مشهد من يومك", 40, "أول سطر يحط المشاهد في موقف يعيشه كل يوم (مثل: «كل صباح تاكل بيضة على الفطور، صح؟»)، "
             "وفيه رقم صحيح إذا موجود في النص الموسوعي أو مشهور ومؤكد، والسطر الثاني يقلب الموقف بمفاجأة "
             "(مثل: «بس فيه طير يبيض أكثر من الدجاجة بكثير!»)."),
    "result": ("النتيجة أول", 15, "أول سطر هو أدهش لحظة في الحلقة نفسها، يُقال كأنه خبر عاجل، بدون نداء بالاسم في أوله."),
    "shock": ("حقيقة صادمة", 15, "أول سطر أغرب جزء في المعلومة أو الحكاية بجملة قصيرة تصدم (مثل: «هذا الطير يطلع وعنده مخالب في جناحه!»)."),
    "question": ("سؤال", 15, "أول سطر سؤال محيّر ما يعرف جوابه أغلب الناس (مثل: «ليش الجمل ما يموت من العطش؟»)."),
    "challenge": ("تحدي", 15, "أول سطر يتحدى المشاهد يعرف الجواب قبل زوزو (مثل: «تتوقع تعرف السر قبل زوزو؟ عندك ثلاث ثواني!»)."),
}


# Fantasy tales without a library entry get a fresh mix of place, thing and twist that no earlier episode used. The mix
# is saved inside the episode's own hidden release line (<!--zk {"seed": ...}-->) and in data/history.jsonl.
FANTASY_PLACES = """قاع البحر، جزيرة مجهولة، سفينة قديمة، منارة بعيدة، مغارة الكنز، الغابة السحرية، قلعة في الصحراء، واحة مسحورة،
سوق المدينة القديمة، قصر من الرمل، مملكة فوق السحاب، كهف الكريستال، بئر الأمنيات، مدينة تحت الأرض، جبل الصدى، وادي الفراشات،
سفينة طايرة، مكتبة الكتب اللي تتكلم، ورشة المخترع العجيب، حديقة الوقت، سوق الأمنيات، نهر العسل، قطار الليل السحري،
خيمة الحكواتي، مدينة الألعاب العملاقة، جزيرة السلاحف، برج الساعة، صحراء النجوم، قرية الثلج، ميناء الحكايات""".replace("\n", "")
FANTASY_THINGS = """الدجاجة اللي تبيض ذهب، السمكة اللي تحقق الأمنيات، المصباح العجيب، البساط الطاير، المرآة اللي تتكلم، الخريطة اللي تتغير،
المفتاح الذهبي، الصندوق اللي ما ينفتح، الزجاجة اللي فيها رسالة، البوصلة اللي تأشر على الأمنية، النجمة الطايحة، القبعة اللي تخفي،
الساعة اللي توقف الوقت، الحذاء اللي يركض لحاله، الريشة اللي تكتب لحالها، الجرة اللي تتكلم، الشجرة اللي تثمر حلاوة،
البيضة العملاقة، الحجر اللي يضوي، الجمل الطاير، الصقر الحكيم، السلحفاة اللي عمرها مية سنة، الببغاء اللي يعرف الأسرار،
القمر الصغير اللي طاح، السحابة اللي تمطر حلاوة، الظل اللي يمشي لحاله، الكتاب اللي يسحبك لداخله، القارب الورقي العملاق،
الفانوس الملون، الحصالة اللي تتكلم، التاج الضايع، الخاتم اللي يخلي الحيوانات تتكلم، الدمية اللي تتحرك بالليل، الجرس السحري،
الوردة اللي ما تذبل، الكنز المدفون، القطة اللي تتكلم، السيف الخشبي اللعبة، العصا اللي تكبّر الأشياء، الوسادة اللي تحقق الأحلام""".replace("\n", "")
STORY_TWISTS = """سر قديم ينكشف، أمنية تتحقق بالمقلوب، الطمع يخسّر صاحبه، الصغير الذكي يغلب الكبير، الكنز طلع شي غير متوقع،
اللغز يحتاج تعاون الاثنين، الشي المخيف طلع طيب، الوقت يرجع لورا، الكلمة السحرية الغلط، الطريق المختصر طلع أطول،
الحيوان يرد الجميل، الصدق ينقذ الموقف، الخريطة ناقصة قطعة، الباب اللي يفتح بالضحكة، الأمنية الثالثة،
اللي ضايع كان قريب طول الوقت، سباق قبل غروب الشمس، تبادل الأجسام لدقيقة، الضيف الغامض طلع صاحب المكان، الوعد اللازم ينوفى""".replace("\n", "")


def _items(text):
    return [x.strip() for x in text.split("،") if x.strip()]


FANTASY_PLACES, FANTASY_THINGS, STORY_TWISTS = _items(FANTASY_PLACES), _items(FANTASY_THINGS), _items(STORY_TWISTS)


def ar_titles(titles):
    """English Wikipedia title -> its Arabic Wikipedia title ("" when Arabic Wikipedia has no article on it), one request
    for up to 50 titles. None when Wikipedia could not be asked."""
    url = ("https://en.wikipedia.org/w/api.php?action=query&format=json&redirects=1&prop=langlinks&lllang=ar&lllimit=500"
           "&titles=" + urllib.parse.quote("|".join(titles[:50])))
    try:
        j = json.load(urllib.request.urlopen(urllib.request.Request(
            url, headers={"User-Agent": "zk-short/1.0 (lumaa.nuqtah@gmail.com)"}), timeout=30))
    except Exception as e:  # noqa: BLE001 - the caller then takes the subject without this check
        event("known", "wikipedia", False, e)
        return None
    q = j.get("query") or {}
    back = {}
    for k in ("normalized", "redirects"):
        for x in q.get(k) or []:
            back[x["to"]] = back.get(x["from"], x["from"])
    out = {t: "" for t in titles[:50]}
    for pg in (q.get("pages") or {}).values():
        ar = next((ll.get("*") or ll.get("title") or "" for ll in pg.get("langlinks") or []), "")
        src = pg.get("title", "")
        while src in back and src not in out:
            src = back[src]
        if src in out:
            out[src] = ar
    return out


KNOWN_VIEWS = 300   # views of the Arabic article in the last 30 days: camel ~2800, phoenix ~830, manganese nodule ~17


def ar_views(titles):
    """Arabic Wikipedia title -> its page views over the last 30 days (up to 50 titles; the API answers them in parts,
    followed with its continue token). None on failure."""
    base = ("https://ar.wikipedia.org/w/api.php?action=query&format=json&prop=pageviews&pvipdays=30&redirects=1"
            "&titles=" + urllib.parse.quote("|".join(titles[:50])))
    out, back, cont = {t: 0 for t in titles[:50]}, {}, {}
    try:
        for _ in range(12):
            url = base + "".join(f"&{k}={urllib.parse.quote(str(v))}" for k, v in cont.items())
            j = json.load(urllib.request.urlopen(urllib.request.Request(
                url, headers={"User-Agent": "zk-short/1.0 (lumaa.nuqtah@gmail.com)"}), timeout=30))
            q = j.get("query") or {}
            for k in ("normalized", "redirects"):
                for x in q.get(k) or []:
                    back[x["to"]] = back.get(x["from"], x["from"])
            for pg in (q.get("pages") or {}).values():
                src = pg.get("title", "")
                while src in back and src not in out:
                    src = back[src]
                if src in out and pg.get("pageviews"):
                    out[src] = sum(int(v or 0) for v in pg["pageviews"].values())
            cont = j.get("continue") or {}
            if not cont:
                break
    except Exception as e:  # noqa: BLE001 - then the Arabic article alone decides
        event("known", "wikipedia-views", False, e)
        return None
    return out


def _known(pool, candidates):
    """Keeps the subjects a Saudi child can know: for facts and legendary creatures and objects from Wikipedia, only the
    ones Arabic Wikipedia has an article on (obscure ones like a Basque wolf spirit are left out). Returns
    [(item, angle, arabic_name)] in the same order; everything passes when Wikipedia cannot be asked."""
    need = [it["t"] for it, _ in candidates if re.search(r"[A-Za-z]", it.get("t", ""))
            and (pool in ("fact", "make") or str(it.get("s", "")).startswith(("Legendary creature", "Mythical object")))]
    ar = ar_titles(list(dict.fromkeys(need))) if need else {}
    if ar is None:
        return [(it, a, "") for it, a in candidates]
    views = ar_views(list(dict.fromkeys(v for v in ar.values() if v))) if any(ar.values()) else {}
    out = [(it, a, ar.get(it.get("t", ""), "")) for it, a in candidates
           if it.get("t", "") not in need or (ar.get(it["t"]) and (views is None or views.get(ar[it["t"]], 0) >= KNOWN_VIEWS))]
    event("known", "wikipedia", True, f"{len(out)} of {len(candidates)} subjects well known in Arabic "
                                      f"(article and {KNOWN_VIEWS}+ views a month)")
    return out


def _library_seed(label, pool, angles, seeds, rnd, gap=120, only=None):
    """One library entry + one way of telling it that no earlier episode used; the same entry also waits `gap` episodes.
    The idea and the script get the entry's own text, so the episode follows the real tale. `only` keeps the entries of
    one group (it falls back to the whole library when that group has nothing left)."""
    items = load_pool(pool)
    if only:
        part = [it for it in items if only(it)]
        recent_ids = {x.split("|")[1] for x in seeds[:gap] if x.count("|") == 2}
        if [it for it in part if it["i"] not in recent_ids]:
            items = part
    if not items:
        return None
    used = set(seeds)
    mine = [x.split("|") for x in seeds if x.count("|") == 2 and x.split("|")[0] == label]
    told = {m[1] for m in mine}
    recent = {x.split("|")[1] for x in seeds[:gap] if x.count("|") == 2}
    known, seen, first = [], set(), None
    for _round in range(3 if pool in ("fact", "legend", "make") else 1):   # up to 3 batches of 40 until a well-known one
        fresh = []
        for _ in range(4000):  # random tries first: the libraries hold thousands of entries
            it, a = rnd.choice(items), rnd.choice(angles)
            if f"{label}|{it['i']}|{a}" not in used and it["i"] not in recent and it["i"] not in seen:
                seen.add(it["i"])
                fresh.append((it, a))
                if len(fresh) >= 40:
                    break
        if not fresh:
            break
        first = first or fresh[0]
        known = _known(pool, fresh) if pool in ("fact", "legend", "make") else [(it, a, "") for it, a in fresh]
        if known:
            break
    if not first:
        combos = [(it, a) for it in items for a in angles if f"{label}|{it['i']}|{a}" not in used]
        first = rnd.choice(combos) if combos else (rnd.choice(items), rnd.choice(angles))
    it, a, ar_name = (known or [(first[0], first[1], "")])[0]
    again = "\nهذي انحكت قبل بطريقة ثانية في القناة، فخل الحلقة مختلفة تماماً عنها." if it["i"] in told else ""
    title, src, text = it.get("t", ""), it.get("s", ""), (it.get("x") or "")[:3500]
    if pool == "fact":
        name = re.sub(r"\s*\(.*?\)", "", title).strip()
        ar_clean = re.sub(r"\s*\(.*?\)", "", ar_name).strip()
        called = f"اسمه بالعربي المعروف: «{ar_clean}»" if ar_clean else "اكتب اسمه بالعربي"
        note = (f"جواب اللغز: {name} ({called}، والمجموعة: {src}). الاسم ما ينقال إلا في آخر سطر.\nطريقة اللغز: {a}.{again}"
                if label == "لغز" else f"موضوع الحلقة: {name} ({called}، والمجموعة: {src}).\nالزاوية: {a}.{again}")
        return {"place": label, "thing": it["i"], "twist": a, "key": f"{label}|{it['i']}|{a}", "title": name,
                "wiki": title, "ar": ar_name, "note": note}
    if pool == "myth":
        note = (f"المعلومة الشائعة والحقيقة عنها (من قائمة ويكيبيديا للمفاهيم الخاطئة الشائعة، بالإنجليزي، والمجموعة: {src}):\n"
                f"{text}\nطريقة الطرح: {a}.\nالحلقة تقول بس اللي في هذا النص، وأسماء الأشياء بالعربي المعروف.{again}")
        return {"place": label, "thing": it["i"], "twist": a, "key": f"{label}|{it['i']}|{a}", "note": note,
                "title": title, "reference": text}
    if pool == "make":
        note = (f"الحلقة عن كيف يُصنع: {title} (اكتب اسمه بالعربي).\nالزاوية: {a}.\n"
                f"اذكر بس الخطوات المعروفة والمؤكدة لصنعه وبالترتيب الحقيقي، ولا تخترع خطوات، وبدون أرقام دقيقة إلا المشهورة.{again}")
    elif src.startswith(("Legendary creature", "Mythical object")):
        what = "الكائن الأسطوري" if src.startswith("Legendary") else "الشي الأسطوري"
        origin = src.split("(", 1)[1].rstrip(")") if "(" in src else ""
        named = re.sub(r"\s*\(.*?\)", "", ar_name).strip() if ar_name else title
        note = (f"الحلقة حكاية خيالية كاملة عن {what}: «{named}»{' من ' + origin if origin else ''}"
                f"{' (بالإنجليزي: ' + title + ')' if ar_name else ''}.\nوصفه في الأساطير: {text}\n"
                f"طريقة السرد: {a}.\nزوزو وكيكي يلقونه في مغامرة لها بداية وذروة ونهاية في نفس الحلقة، وشكله لطيف مو مخيف.{again}")
    elif src == "مجمع الأمثال":
        note = (f"الحلقة حكاية تمثّل المثل العربي: «{title}».\nمعناه وقصته: {text}\nطريقة السرد: {a}.\n"
                f"الحكاية بأسلوب اليوم، وفي آخرها يُقال المثل.{again}")
    else:
        note = (f"الحكاية ({label}{' - ' + src if src else ''}){': «' + title + '»' if title else ''}.\n"
                f"نصها الأصلي (ممكن يكون بلغة ثانية): {text}\nطريقة السرد: {a}.\n"
                f"احكها بالسعودي مختصرة في 25 ثانية، والتزم بأحداثها إلا اللي تغيره طريقة السرد، وزوزو وكيكي يمثلون أدوارها. "
                f"أي شي فيها عنف أو ما يناسب العائلة بدّله بشي لطيف.{again}")
    return {"place": label, "thing": it["i"], "twist": a, "key": f"{label}|{it['i']}|{a}", "note": note,
            "title": title}


CAT_RE = re.compile(r"\b(cat|cats|kitten|kittens|lion|lions|tiger|tigers|leopard|cheetah|lynx|caracal|serval|ocelot|jaguar|"
                    r"cougar|puma)\b", re.I)
NOT_CAT = re.compile(r"\b(sea lion|shark|seal|tamarin|flea|meat|jellyfish|antlion|fish)\b", re.I)


def is_cat(it):
    t = str(it.get("t") or "")
    return it.get("s") == "حيوان" and bool(CAT_RE.search(t)) and not NOT_CAT.search(t)


# Which subjects facts and riddles come from (owner 2026-12-23: children love animals, cats and nature; 2026-12-24:
# more animals and food, the subjects of the long-form channel studied that day).
# 2026-12-30: animals only (the only subjects that reached viewers).
FACT_MIX = [
    ("قطط", 25, is_cat),
    ("حيوانات", 75, lambda it: it.get("s") == "حيوان" and not is_cat(it)),
]


# Saudi seasons (owner 2026-12-27): about a quarter of the facts and riddles of a month take a subject of its season,
# from library/fact (English Wikipedia titles, without the bracketed part).
SEASON_SHARE = 0.25
_WINTER = ["Truffle", "Rain", "Frost", "Fog", "Hail", "Thunderstorm", "Lightning", "Cloud", "Rainbow", "Winter", "Snow",
           "Bustard", "Falcon", "Peregrine falcon", "Camel", "Dromedary", "Coffee", "Ginger", "Cardamom", "Milk", "Wadi",
           "Flood", "Hedgehog", "Jerboa", "Fennec fox", "Sheep"]
_SPRING = ["Truffle", "Rain", "Rainbow", "Desert", "Cloud", "Locust", "Honey bee", "Honey", "Dust storm", "Gazelle",
           "Arabian oryx", "Monitor lizard", "Jerboa", "Falcon"]
_SUMMER = ["Date palm", "Watermelon", "Mango", "Summer", "Sun", "Dust storm", "Dune", "Oasis", "Fennec fox", "Camel", "Fig",
           "Pomegranate", "Canopus"]
_AUTUMN = ["Canopus", "Pleiades", "Rain", "Cloud", "Wind", "Falcon", "Peregrine falcon", "Bustard", "Olive", "Pomegranate",
           "Date palm", "Thunderstorm"]
SEASON_TOPICS = {12: _WINTER, 1: _WINTER, 2: _SPRING, 3: _SPRING, 4: _SPRING, 5: _SUMMER, 6: _SUMMER, 7: _SUMMER,
                 8: _SUMMER, 9: _AUTUMN, 10: _AUTUMN, 11: _AUTUMN}


def base_title(it):
    return re.sub(r"\s*\(.*?\)", "", str(it.get("t") or "")).strip()


# Tales (owner 2026-12-27): children's channels show animal fables with a lesson draw the most; world and Arabic tales
# are taken only among the ones with animals in them (Aesop, Phaedrus, Kalila wa Dimna, Juha, proverbs...).
ANIMAL_TALE = re.compile(
    r"\b(fox|foxes|lion|lions|wolf|wolves|mouse|mice|rat|ant|ants|grasshopper|crow|raven|eagle|hawk|dove|pigeon|tortoise|"
    r"turtle|hare|rabbit|frog|frogs|donkey|ass|mule|horse|camel|elephant|monkey|ape|bear|deer|stag|goat|sheep|lamb|ox|bull|"
    r"cow|dog|hound|cat|cock|hen|rooster|goose|duck|swan|stork|crane|peacock|owl|sparrow|lark|nightingale|parrot|bee|wasp|"
    r"fly|spider|snake|serpent|crab|fish|whale|jackal|hyena|leopard|tiger|squirrel|hedgehog|weasel|beaver|boar|partridge|"
    r"heron|jay|kite|bat|Fuchs|Löwe|Wolf|Maus|Esel|Hund|Katze|Hahn|Henne|Gans|Pferd|Bär|Rabe|Ziege|Schaf|Frosch|Hase|Igel|"
    r"Vogel|Fisch|Kamel)\b|أسد|ثعلب|ذئب|فأر|غراب|حمار|حمامة|سلحفاة|قرد|فيل|أرنب|جمل|كلب|سنور|ديك|دجاجة|بطة|طائر|حية|ضفدع|"
    r"نملة|النمل|جرذ|ابن آوى|ثور|بقرة|غزال|ظبي|نسر|عقاب|بوم|سمكة|السمك|سرطان|قنفذ|حمام|سنجاب|ببغاء|طاووس|قطاة|عصفور", re.I)


def is_animal_tale(it):
    return len(ANIMAL_TALE.findall(str(it.get("t") or "") + " " + str(it.get("x") or "")[:1500])) >= 3


# What the old Arab books said about an animal (library/heritage: al-Damiri, who quotes al-Jahiz, and al-Qazwini), keyed
# by its Arabic name without the article. A third of the animal facts that have such an entry compare it with science.
HERITAGE_SHARE = 0.35


def _heritage_key(name):
    k = norm_ar(re.sub(r"\s*\(.*?\)", "", str(name or "")))
    return re.sub(r"^ال", "", k.split(" و")[0].strip())


def heritage_note(seed, rnd):
    """Adds an old book's description of the seed's animal; the writer quotes it as «قالوا زمان» and the encyclopedia
    text decides whether it was right."""
    if not seed or not seed.get("ar") or "حيوان" not in seed.get("note", "") or rnd.random() >= HERITAGE_SHARE:
        return seed
    want = _heritage_key(seed["ar"])
    hit = next((it for it in load_pool("heritage") if _heritage_key(it.get("t")) == want), None)
    if not hit:
        return seed
    seed["heritage"] = f"{hit['s']}: {hit['x'][:700]}"
    seed["note"] += (f"\nقالوا زمان: هذا وصف {hit.get('t')} في كتاب «{hit['s']}» قبل مئات السنين:\n{hit['x'][:700]}\n"
                     "اختر منه شي واحد قالوه القدماء عنه، وقله في الحلقة على إنه «قالوا زمان في كتاب …»، وبعدها كيكي تقول "
                     "وش يقول العلم اليوم من النص الموسوعي: صح ولا غلط، وليش. ممنوع تقول إن كلام القدماء صحيح إلا إذا النص "
                     "الموسوعي يقوله.")
    return seed


def pick_seed(kind, hist, rnd, month=None):
    """Facts take a subject and an angle from library/fact; tales an entry from one of the libraries (world, legend,
    Arabic) or a fresh fantasy mix (the thing kept away from the last 20 episodes and the place from the last 6);
    "how is it made" an item and an angle. Occasions and the owner's own topics get no seed."""
    seeds = [h.get("seed") or "" for h in hist]
    if kind == "game":
        return game_seed(hist, rnd)
    if kind == "truefalse":
        return _library_seed("صح ولا غلط", "myth", TRUEFALSE_ANGLES, seeds, rnd, only=lambda it: it.get("s") == "حيوان")
    if kind in ("fact", "riddle"):
        group = rnd.choices(FACT_MIX, weights=[g[1] for g in FACT_MIX])[0]
        only = group[2]
        season = set(SEASON_TOPICS.get(month) or [])
        if season and rnd.random() < SEASON_SHARE:
            only = lambda it: base_title(it) in season and it.get("s") == "حيوان"  # noqa: E731
        if kind == "riddle":
            return _library_seed("لغز", "fact", RIDDLE_ANGLES, seeds, rnd, only=only)
        return heritage_note(_library_seed("سر", "fact", FACT_ANGLES, seeds, rnd, only=only), rnd)
    if kind not in ("story", "make"):
        return None
    if kind == "make":
        got = _library_seed("كيف يصنع", "make", MAKE_ANGLES, seeds, rnd)
        if got:
            return got
    if kind == "story":
        pool = rnd.choices(list(STORY_POOLS), weights=[v[1] for v in STORY_POOLS.values()])[0]
        fable = pool in ("world", "arab")
        got = (_library_seed(STORY_POOLS[pool][0], pool, TALE_ANGLES, seeds, rnd, only=is_animal_tale if fable else None)
               if pool != "fantasy" else None)
        if got:
            if fable:
                got["note"] += "\nإذا الحكاية فيها عبرة، آخر سطر يقولها بجملة قصيرة سهلة يفهمها الطفل."
            return got
    places, things, twists = FANTASY_PLACES, FANTASY_THINGS, STORY_TWISTS
    used = set(seeds)
    recent_things = {x.split("|")[1] for x in seeds[:20] if x.count("|") == 2}
    recent_places = {x.split("|")[0] for x in seeds[:6] if x.count("|") == 2}
    best = None
    for _ in range(2000):
        p, t, w = rnd.choice(places), rnd.choice(things), rnd.choice(twists)
        key = f"{p}|{t}|{w}"
        if key in used:
            continue
        best = best or key
        if t in recent_things or p in recent_places:
            continue
        best = key
        break
    p, t, w = (best or f"{places[0]}|{things[0]}|{twists[0]}").split("|")
    return {"place": p, "thing": t, "twist": w, "key": f"{p}|{t}|{w}"}


def ground_fact(seed):
    """Adds the subject's Wikipedia article to the seed note, so the fact comes from the encyclopedia text."""
    if not seed or not seed.get("wiki"):
        return seed
    try:
        ref = wiki_text(seed["wiki"])
        if len(ref) < 400:
            raise ValueError(f"article too short ({len(ref)})")
        event("fact", "wikipedia", True, f"{seed['wiki']} {len(ref)} chars")
        if seed.get("place") == "لغز":
            seed["note"] += ("\nهذا نص موسوعي عن جواب اللغز بالإنجليزي. اختر منه 3 أو 4 تلميحات صحيحة ومدهشة تنرسم في الصورة، "
                             "من الأصعب للأسهل، ولا تذكر أي معلومة مو موجودة فيه:\n" + ref)
        else:
            seed["note"] += ("\nهذا نص موسوعي عنه بالإنجليزي. اختر منه حقيقة وحدة مدهشة تناسب الزاوية، تدهش طفل عمره 10 سنين "
                             "وتنرسم في الصورة، ولا تذكر أي معلومة مو موجودة فيه:\n" + ref)
        seed["reference"] = ref
    except Exception as e:  # noqa: BLE001 - without the article the writer uses only famous, certain facts
        event("fact", "wikipedia", False, e)
        seed["note"] += "\nاختر حقيقة مشهورة ومؤكدة في الموسوعات عنه، وإذا ما تعرفه زين اختر أشهر حقيقة مؤكدة عنه فقط."
    return seed


def heal_models():
    """The ModelScope chat models for this run (they only turn Google searches into background hooks; episodes are
    written by Gemini alone): ModelScope's live list (public, no key, no quota), ranked by WRITER_PREFS, each one asked
    for one word; the strongest four that answer are kept, with the request form each accepts. Small models are never
    used. Any failure keeps the configured list."""
    try:
        data = json.loads(urllib.request.urlopen(urllib.request.Request(MS + "v1/models", headers={"User-Agent": "zk"}),
                                                 timeout=20).read().decode())
        live = {m["id"]: int(m.get("created") or 0) for m in data.get("data", []) if m.get("id")}
    except Exception as e:  # noqa: BLE001 - the list is advice only
        event("models", "modelscope", False, e)
        return list(CHAT_MODELS)
    cands = []
    for pref in WRITER_PREFS:
        cands += sorted((x for x in live if x.startswith(pref) and x not in cands and not MODEL_SKIP.search(x)
                         and not small_model(x)), key=lambda x: -live[x])
    cands += [m for m in CHAT_MODELS if m in live and m not in cands]
    good, refused = [], []
    for m in cands:
        if len(good) >= 4:
            break
        why = ms_probe(m)
        (refused.append(f"{m} ({why})") if why else good.append(m))
    event("models", "modelscope", bool(good), " > ".join(good) + (f" | refused: {'; '.join(refused)}" if refused else ""))
    return good or list(CHAT_MODELS)


def ms_probe(model):
    """'' when the model answers a one-word request (its request form is remembered), else the short reason."""
    body = {"model": model, "temperature": 0, "max_tokens": 16, "messages": [{"role": "user", "content": "قل: تم"}]}
    for mode in ("nothink", "plain"):
        b = dict(body, enable_thinking=False) if mode == "nothink" else body
        try:
            ms_req("POST", "v1/chat/completions", b, timeout=60)
            _MS_MODE.setdefault(model, mode)
            return ""
        except MsHTTPError as e:
            txt = str(e)
            if "no provider" in txt or "does not have access" in txt or e.code in (401, 403, 404, 429):
                return "no provider" if "no provider" in txt else ("no access" if e.code in (401, 403) else str(e.code))
        except Exception as e:  # noqa: BLE001 - a timeout or a broken answer: not usable now
            return type(e).__name__
    try:
        ms_stream(dict(body), timeout=60)
        _MS_MODE.setdefault(model, "stream")
        return ""
    except Exception as e:  # noqa: BLE001
        return str(getattr(e, "code", "")) or type(e).__name__


def pick_hook(rnd):
    learned = load_weights("hooks", HOOKS)
    names = list(HOOKS)
    if set(learned) != set(names):          # learned shares count only when they cover every opening
        learned = {}
    return rnd.choices(names, weights=[learned.get(n, HOOKS[n][1]) for n in names])[0]


IDEA_PROMPT = """أنت كاتب لقناة أنيميشن سعودية اسمها «زوزو وكيكي» (كيكي بنت ذكية تعرف أسرار العالم والحكايات، وزوزو ولد فضولي بنظارة).
اقترح فكرة حلقة جديدة قصيرة، تبدأ بأدهش لحظة وتشد من أول ثانية.
النوع: {kind_name} — {kind_rules}
الوقت والمناسبة: {calendar}
هذي شورتس عربية في المعلومات والحكايات والأساطير نجحت هالأسبوع أكثر من العادة (عدد المرات = مشاهداتها مقارنة بمتوسط قناتها)، ومعها وصفات استخرجناها من مشاهدة أنجحها. استلهم منها نوع الدهشة وطريقة البداية والبناء، بدون نسخ الفكرة وبدون أي اسم شخص أو قناة:
{trends}
وهذا اللي يبحث عنه الناس في السعودية اليوم في قوقل. اختياري: استخدمه فقط إذا يركب طبيعي على الفكرة كخلفية للموقف، وبدون أي اسم:
{search}
هذي أفكار وعناوين حلقات سابقة، ممنوع تكرارها أو تقديم فكرة قريبة منها أو نفس المعلومة أو الحكاية بشكل ثاني:
{history}
{rejected}
{seed}
{reference}الشروط: الفكرة جديدة ومنطقية وصحيحة 100% (مدهشة في المعلومات وكيف يُصنع، ومشوّقة في الحكايات والأساطير)، بدون مقالب ولا نكت مفتعلة، تناسب العائلة السعودية، وتصلح لشخصيتين، وتنكتب بسطر واحد واضح بدون حشو.
الأمان: الفكرة لازم تكون آمنة تماماً لو قلدها طفل. ممنوع نهائياً: طفل يشعل النار أو يلعب فيها، والولاعات والكبريت والغاز والكهرباء والأفياش والسكاكين والأدوات الحادة والأدوية والمنظفات والأماكن العالية والخنق والضرب والأكل المضر وإيذاء الحيوانات وتخريب الأغراض والتخويف القاسي. أما النار نفسها في الكشتة والسمر والدلة فهي من حياتنا ومسموحة، والكبار هم اللي يتعاملون معها.
اختر الجمهور الأنسب للفكرة: kids أو teens أو all.
أعد JSON فقط: {{"idea": "سطر واحد باللهجة السعودية يوصف الفكرة وأدهش لحظة فيها بحد أقصى 35 كلمة", "audience": "kids أو teens أو all"}}"""


TRENDS_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data", "trends.json")


def _trends_file():
    try:
        return json.load(open(TRENDS_FILE, encoding="utf-8"))
    except (OSError, ValueError):
        return {}


# Reverse engineering of the week's winners: the dashboard writes the outlier list once a day; the first episode after
# each new list has Gemini watch the best ones itself (public YouTube links as video parts; free tier up to 8 hours of
# YouTube video a day) and write down why each works: the opening, what the first second shows, the beats, the pacing,
# the ending. The fields follow the open-source video-content-analyzer skill (github.com/bradautomates/head-of-content,
# MIT). The formulas go back into data/trends.json (committed with the history), so later episodes reuse them.
VIRAL_MAX, VIRAL_BATCH = 10, 5
# Watching the outliers starts on Flash-Lite: the free tier gives the Flash models only 20 requests a day per project
# (AI Studio rate-limit page, 2026-12-23) and those are kept for writing the episodes; Flash-Lite has 500.
VIRAL_MODELS = [m.strip() for m in os.environ.get(
    "GEM_VIRAL_MODELS", "gemini-3.5-flash-lite,gemini-3.8-flash,gemini-3.6-flash,gemini-flash-latest").split(",") if m.strip()]
# Outliers that the searches catch but that are no model for this channel: worship, health claims, sport, politics.
OFF_TOPIC = re.compile(r"(?:الله|دعاء|اسلام|إسلام|قرآن|قران|حديث|صلاة|أذان|اذان|رمضان|فوائد|علاج|مرض|دواء|كرة|مباراة|نادي|"
                       r"لاعب|عسكر|جيش|خيانة|[أا]نبياء|سجود|ﷺ|موسى|يوسف|football|soccer|legends?\b)|"
                       r"(?<!\w)(?:ال)?(?:حب|نبي|رسل)(?!\w)", re.I)
# A new reference is chosen once a week (owner 2026-12-24), not with every new outlier list.
VIRAL_DAYS = 7


def usable_outlier(x):
    t = str(x.get("title") or "")
    return bool(t) and not unsafe(t) and not BLOCK_WORDS.search(t) and not OFF_TOPIC.search(t)
VIRAL_PROMPT = """هذي {n} شورتس عربية نجحت هالأسبوع أكثر بكثير من متوسط قنواتها، بنفس ترتيب المقاطع المرفقة:
{videos}
شاهد كل مقطع بنفسك (الصورة والصوت) وحلّل ليش نجح، عشان قناة أنيميشن سعودية عائلية بطلاها زوزو (ولد فضولي) وكيكي (بنت ذكية) تتعلم منه طريقة البداية والبناء بدون ما تنسخ الموضوع. لكل مقطع اكتب بالعربي البسيط:
kind (fact للمعلومة، story للحكاية أو الأسطورة، make لكيف يُصنع)، hook (طريقة البداية بجملة عامة مثل: سؤال محيّر، حقيقة صادمة، النهاية أولاً)، opening_line (أول جملة تنقال أو تنكتب تقريباً)، first_second (وش يشوف المشاهد في أول ثانية بالضبط)، beats (من 3 إلى 6 مراحل مختصرة بالترتيب)، pacing (سرعة القطعات وطول المقطع)، ending (كيف ينتهي: سؤال، قلبة، رجعة للبداية)، why (ليش الناس يكملون ويعيدون)، lesson (درس واحد عملي لزوزو وكيكي).
بدون أسماء أشخاص أو قنوات أو دول، وبدون سياسة أو دين أو أي شيء خطير. إذا ما قدرت تشاهد مقطع تجاهله.
fits: true فقط إذا موضوع المقطع حيوانات أو طبيعة أو أكل أو كيف يُصنع شي أو حكاية أو أسطورة أو لغز أو كرتون أطفال، و false لأي موضوع ديني أو عن أشخاص حقيقيين أو غيره.
أعد JSON فقط: {{"formulas": [{{"n": رقم المقطع, "fits": true, "kind": "", "hook": "", "opening_line": "", "first_second": "", "beats": [""], "pacing": "", "ending": "", "why": "", "lesson": ""}}]}}"""


def viral_batch(batch):
    key = os.environ.get("GEMINI_KEY")
    if not key:
        raise RuntimeError("GEMINI_KEY missing")
    parts = [{"fileData": {"fileUri": "https://www.youtube.com/watch?v=" + x["id"]}} for x in batch]
    parts.append({"text": VIRAL_PROMPT.format(n=len(batch), videos="\n".join(
        f"{i + 1}) {x.get('title', '')} ({x.get('score', '?')}x)" for i, x in enumerate(batch)))})
    body = json.dumps({"contents": [{"role": "user", "parts": parts}],
                       "generationConfig": {"temperature": 0.3, "maxOutputTokens": 8192,
                                            "responseMimeType": "application/json"}}).encode()
    last = ""
    for model in VIRAL_MODELS:
        if model in _GEM_SKIP:
            continue
        req = urllib.request.Request(GEM_TEXT_URL.format(model), data=body,
                                     headers={"Content-Type": "application/json", "x-goog-api-key": key})
        use("gemini_video")
        use("gemini:" + model)
        t0 = time.time()
        try:
            j = json.load(urllib.request.urlopen(req, timeout=420))
            parts_out = (((j.get("candidates") or [{}])[0].get("content") or {}).get("parts")) or []
            txt = "".join(x.get("text", "") for x in parts_out if not x.get("thought"))
            got = json.loads(txt[txt.find("{"): txt.rfind("}") + 1]).get("formulas") or []
        except urllib.error.HTTPError as e:
            last = f"{model} HTTP {e.code}: {e.read().decode()[:160]}"
            event("viral", model, False, last)
            if e.code == 429:
                _GEM_SKIP.add(model)          # this model's daily limit is used up: the writers skip it too
            continue
        except Exception as e:  # noqa: BLE001 - next model
            last = f"{model}: {e}"
            event("viral", model, False, last)
            continue

        def c(v, n):
            return re.sub(r"\s+", " ", str(v or "")).strip()[:n]
        out = []
        for x in got:
            if not isinstance(x, dict) or not x.get("hook") or not isinstance(x.get("beats"), list) or not x["beats"]:
                continue
            try:
                src = batch[int(x.get("n") or 0) - 1]
            except (ValueError, IndexError):
                src = {}
            out.append({"kind": x.get("kind") if x.get("kind") in ("fact", "story", "make", "riddle", "truefalse") else "fact",
                        "hook": c(x.get("hook"), 160), "opening_line": c(x.get("opening_line"), 160),
                        "first_second": c(x.get("first_second"), 240), "beats": [c(b, 140) for b in x["beats"][:6]],
                        "pacing": c(x.get("pacing"), 160), "ending": c(x.get("ending"), 160), "why": c(x.get("why"), 240),
                        "lesson": c(x.get("lesson"), 200), "score": src.get("score"), "video": src.get("id", ""),
                        "title": c(src.get("title"), 120), "fits": x.get("fits") is True, "model": model})
        if out:
            event("viral", model, True, f"{len(out)} of {len(batch)} videos in {time.time() - t0:.0f}s")
            return out
        last = f"{model}: no formulas"
        event("viral", model, False, last)
    raise RuntimeError(last or "no Gemini model")


def refresh_formulas():
    """Runs once a week (or when the stored formulas predate the "fits" field), on the latest outlier list; never blocks
    the episode."""
    d = _trends_file()
    items = [x for x in d.get("items", []) if x.get("id") and usable_outlier(x)]
    old = d.get("formulas") or []
    try:
        age = time.time() - datetime.datetime.fromisoformat(str(d.get("formulas_updated"))).timestamp()
    except (TypeError, ValueError):
        age = 1e9
    fresh = age < VIRAL_DAYS * 86400
    if not items or (old and all("fits" in f for f in old if isinstance(f, dict)) and fresh):
        return
    top = sorted(items, key=lambda x: -(x.get("score") or 0))[:VIRAL_MAX]
    out, errs = [], []
    for b in range(0, len(top), VIRAL_BATCH):
        try:
            out += viral_batch(top[b:b + VIRAL_BATCH])
        except Exception as e:  # noqa: BLE001 - the other batch may still work
            errs.append(str(e)[:150])
    if out:
        d.update(formulas=out, formulas_from=d.get("updated"), formulas_updated=now_iso(),
                 formulas_note=f"Gemini watched {len(out)} of {len(top)} outliers")
    else:
        d["formulas_note"] = ("analysis failed, older formulas kept: " + " | ".join(errs))[:400]
    json.dump(d, open(TRENDS_FILE, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    log("formulas:", d["formulas_note"])


# ---------------------------------------------------------------- trending games (owner 2026-12-30)
# Once a day the engine reads what Saudi YouTube is searching for and watching in games (search suggestions for general
# words and the first results of general searches, never a fixed list of games), Flash-Lite names the games trending in
# it and which of them suit children, and each one needs an English Wikipedia article, the episode's only source. A new
# trend gets its episode at once, at most one game episode a day, and the same game waits GAME_GAP episodes. The pictures
# never show a real game's characters, logo or name.
GAME_SEEDS = ["لعبة", "العاب", "ترند", "تحديث جديد", "تحدي", "ماب", "جيم", "اقوى لعبة", "لعبة جديدة", "game", "new game"]
GAME_SEARCHES = ["ترند العاب", "لعبة ترند", "العاب جديدة", "trending game"]
GAME_HOURS, GAME_GAP, GAME_MIN_SCORE = 20, 90, 6
GAME_BAD = re.compile(
    r"\b(gta|grand theft|call of duty|warzone|pubg|free ?fire|fortnite|valorant|counter.?strike|cs2|apex|rainbow six|"
    r"resident evil|five nights|fnaf|poppy|huggy|skibidi|horror|zombie|mortal kombat|squid|casino|poker|roulette|"
    r"slot|gacha|battle royale|shooter)\b|رعب|زومبي|قتال|حرب|ببجي|فري فاير|فورتنايت|قراند|كول اوف|قمار|كازينو|رهان", re.I)
GAME_PROMPT = """هذي نتائج بحث يوتيوب في السعودية اليوم في عالم الألعاب (اقتراحات البحث، وعناوين أول النتائج مع مشاهداتها):
{data}
استخرج الألعاب اللي عليها ترند الحين (اسم لعبة محددة، مو كلمة عامة مثل «لعبة» أو «تحدي»)، والنتائج اللي عمرها أكثر من شهر
ما تحسب ترند. لكل لعبة:
name_ar: اسمها مثل ما يكتبه الناس بالعربي، name_en: اسمها الرسمي بالإنجليزي، wiki: عنوان مقالتها في ويكيبيديا الإنجليزية
بالضبط إذا لها مقالة وإلا ""، why: ليش عليها ترند من النتائج فوق بجملة قصيرة، kids: true فقط إذا مناسبة للأطفال (تصنيفها
للجميع أو 10+، بدون دم ولا قتل ولا سلاح على الناس ولا رعب ولا قمار ولا رومانسية)، score: من 1 إلى 10 قوة الترند حسب
النتائج فوق.
أعد JSON فقط: {{"games": [{{"name_ar": "", "name_en": "", "wiki": "", "why": "", "kids": true, "score": 0}}]}}"""


def yt_search_titles(q, limit=12):
    """Titles and view counts of YouTube's first results for a search (the public results page; no key, no quota)."""
    url = "https://www.youtube.com/results?hl=ar&gl=SA&search_query=" + urllib.parse.quote(q)
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0", "Accept-Language": "ar,en;q=0.8"})
    html = urllib.request.urlopen(req, timeout=25).read().decode("utf-8", "replace")
    m = re.search(r"var ytInitialData = (\{.*?\});</script>", html, flags=re.S)
    if not m:
        return []
    out = []
    def walk(o):
        if len(out) >= limit:
            return
        if isinstance(o, dict):
            v = o.get("videoRenderer")
            if isinstance(v, dict):
                t = "".join(r.get("text", "") for r in (v.get("title") or {}).get("runs", []))
                views = (v.get("viewCountText") or {}).get("simpleText", "")
                when = (v.get("publishedTimeText") or {}).get("simpleText", "")
                if t:
                    out.append(f"{t} | {views} | {when}")
            for x in o.values():
                walk(x)
        elif isinstance(o, list):
            for x in o:
                walk(x)
    walk(json.loads(m.group(1)))
    return out


def refresh_games():
    """Once a day: the games trending in Saudi YouTube now, kid-safe ones with a Wikipedia article, best first."""
    d = _trends_file()
    try:
        age = time.time() - datetime.datetime.fromisoformat(str(d.get("games_updated"))).timestamp()
    except (TypeError, ValueError):
        age = 1e9
    if age < GAME_HOURS * 3600:
        return
    rows = []
    for q in GAME_SEEDS:
        try:
            rows += [f"اقتراح: {x}" for x in yt_suggest(q + " ")[:8]]
        except Exception:  # noqa: BLE001 - one seed less
            pass
    for q in GAME_SEARCHES:
        try:
            rows += [f"نتيجة: {x}" for x in yt_search_titles(q)]
        except Exception:  # noqa: BLE001
            pass
    rows = list(dict.fromkeys(r for r in rows if not unsafe(r)))[:160]
    if len(rows) < 10:
        raise RuntimeError(f"too little search data ({len(rows)})")
    games, last = [], None
    for src, model in writers(light=True):
        if dead_writer(src, model):
            continue
        try:
            txt = write_text(src, model, GAME_PROMPT.format(data="\n".join(rows)), temperature=0.2, max_tokens=1500)
            m = re.search(r"\{.*\}", txt, flags=re.S)
            games = (json.loads(m.group(0)) if m else {}).get("games") or []
            break
        except Exception as e:  # noqa: BLE001
            last = e
    if not games and last:
        raise RuntimeError(f"no game list: {last}")
    keep = []
    for g in games:
        if not isinstance(g, dict):
            continue
        name_en, wiki = str(g.get("name_en") or "").strip(), str(g.get("wiki") or "").strip()
        text = " ".join(str(g.get(k) or "") for k in ("name_ar", "name_en", "wiki", "why"))
        try:
            score = float(g.get("score") or 0)
        except (TypeError, ValueError):
            score = 0
        if g.get("kids") is not True or not wiki or GAME_BAD.search(text) or unsafe(text) or score < GAME_MIN_SCORE:
            continue
        try:
            n = len(wiki_text(wiki))
        except Exception:  # noqa: BLE001 - no article, no episode
            continue
        if n >= 800:
            keep.append({"name_ar": str(g.get("name_ar") or name_en)[:60], "name_en": name_en[:80], "wiki": wiki[:120],
                         "why": str(g.get("why") or "")[:200], "score": score})
    d.update(games=sorted(keep, key=lambda g: -g["score"])[:6], games_updated=now_iso(),
             games_note=f"{len(rows)} search rows, {len(games)} games named, {len(keep)} kid-safe with an article")
    json.dump(d, open(TRENDS_FILE, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    event("games", "youtube", True, d["games_note"])


def _game_key(g):
    return re.sub(r"\s+", " ", str(g.get("wiki") or "")).strip().lower()


def game_pick(hist):
    """The strongest stored trend no game episode used in the last GAME_GAP episodes."""
    used = {x.split("|")[1].strip().lower() for x in (h.get("seed") or "" for h in hist[:GAME_GAP]) if x.startswith("لعبة|")}
    for g in _trends_file().get("games") or []:
        if isinstance(g, dict) and g.get("wiki") and _game_key(g) not in used and not GAME_BAD.search(str(g)):
            return g
    return None


def game_due(hist):
    """A game episode when a new trend waits and no game episode was made today."""
    today = datetime.datetime.now(RIYADH).strftime("%Y-%m-%d")
    if any(h.get("kind") == "game" and str(h.get("created", "")).startswith(today) for h in hist[:4]):
        return False
    return game_pick(hist) is not None


def game_seed(hist, rnd):
    g = game_pick(hist)
    if not g:
        return None
    a = rnd.choice(GAME_ANGLES)
    note = (f"الحلقة عن لعبة عليها ترند الحين في السعودية: «{g['name_ar']}» (اسمها الرسمي {g['name_en']}). ليش ترند: "
            f"{g['why']}\nطريقة الطرح: {a}.\nاسم اللعبة ينقال بالكلام بس، وما ينرسم ولا تنرسم شخصياتها أو شعارها.")
    return {"place": "لعبة", "thing": g["wiki"], "twist": a, "key": f"لعبة|{g['wiki']}|{a}", "note": note,
            "title": g["name_en"], "wiki": g["wiki"], "names": [g["name_en"], g["name_ar"], g["wiki"]]}


def game_scrub(story, names):
    """Takes the game's names out of the English picture descriptions (the pictures show an invented game world)."""
    names = sorted({n for n in names if n and len(n) > 2}, key=len, reverse=True)
    if not names:
        return story
    rx = re.compile("|".join(re.escape(n) for n in names), re.I)
    story["setting"] = rx.sub("a colorful made-up video game", story.get("setting") or "")
    for sh in story.get("shots", []):
        sh["scene"] = rx.sub("a colorful made-up video game", sh.get("scene") or "")
    return story


def load_formulas():
    """Formulas extracted by having Gemini watch the week's most outperforming Arabic Shorts, only those in the channel's
    own field (fits) and with a usable title, best first."""
    out = []
    fs = [f for f in _trends_file().get("formulas", []) or [] if isinstance(f, dict) and f.get("fits") is True
          and usable_outlier({"title": f.get("title") or "-"})]
    for f in sorted(fs, key=lambda f: -(f.get("score") or 0)):
        beats = " ← ".join(str(b) for b in (f.get("beats") or [])[:6])
        text = (f"البداية: {f.get('hook', '')} | أول ثانية في الصورة: {f.get('first_second', '')} | البناء: {beats} | "
                f"النهاية: {f.get('ending', '')} | ليش نجح: {f.get('why', '')}")
        if len(text) > 60 and not unsafe(text):
            out.append({"kind": str(f.get("kind") or ""), "text": text[:700], "label": str(f.get("hook", ""))[:80],
                        "opening": str(f.get("opening_line") or "")[:160], "title": str(f.get("title") or "")[:120]})
    return out


def load_trends(limit=12):
    """Outlier Shorts found once a day by the dashboard (data/trends.json in this repo, refreshed in place)."""
    d = _trends_file()
    if not d:
        return "- (لا يوجد)", 0
    rows = [x for x in d.get("items", []) if usable_outlier(x)][:limit]
    themes = [t for t in d.get("themes", []) if isinstance(t, str) and not unsafe(t)][:8]
    text = "\n".join(f"- {x['title']} ({x.get('score', '?')}x)" for x in rows) or "- (لا يوجد)"
    if themes:
        text += "\nأنماط المواضيع المشتركة في الناجح هالأسبوع:\n" + "\n".join(f"- {t}" for t in themes)
    formulas = load_formulas()
    if formulas:
        text += "\nوصفات مستخرجة من مشاهدة أنجح المقاطع:\n" + "\n".join(f"- {f['text']}" for f in formulas[:6])
    return text, len(rows)


def pick_formula(kind, rnd):
    """The week's reference for this kind: the best scoring outlier of the same kind in the channel's field (the
    reference-video method of the channel studied on 2026-12-24), else the best of any kind."""
    fs = load_formulas()
    same = [f for f in fs if f["kind"] == kind]
    return (same or fs)[0] if fs else None


BLOCK_WORDS = re.compile(
    r"(?<!\w)(?:و|ب|ل|ف)?(?:ال)?(?:ملك|ملكة|أمير|امير|أميرة|ولي العهد|وزير|وزارة|رئيس|حكومة|سياسة|سياسي|برلمان|انتخابات|"
    r"حرب|قصف|جيش|هجوم|صاروخ|شهيد|وفاة|توفي|مقتل|قتل|حادث|انفجار|زلزال|غرق|حريق|إعدام|سجن|محكمة|جريمة|مرض|وباء|"
    r"نبي|رسول|مسجد|صلاة|دين|فتوى|إسرائيل|اسرائيل|غزة|فلسطين|إيران|ايران)(?!\w)|"
    r"\b(?:king|prince|princess|minister|president|government|election|war|attack|killed|dead|death|died|crash|israel|gaza|iran)\b",
    re.I)

SEARCH_PROMPT = """هذي أكثر المواضيع بحثاً في قوقل بالسعودية اليوم. نبي نستخدمها كخلفية خفيفة لحلقة عائلية بدون ذكر أي اسم.
القواعد: تجاهل تماماً أي موضوع عن السياسة أو الحكومة أو الملوك والأمراء أو الدين أو الحروب أو الحوادث والوفيات أو الجرائم أو الأمراض أو المشاهير والأشخاص الحقيقيين أو المراهنات.
من الباقي، حوّل كل موضوع يصلح خلفية لمعلومة أو حكاية إلى جملة عامة قصيرة باللهجة السعودية بدون أي اسم شخص أو نادي أو شركة أو برنامج أو مكان، مثل: «الكل يتابع مباراة كبيرة الليلة» أو «موجة برد مفاجئة» أو «نتائج الاختبارات طلعت».
إذا ما فيه شيء يصلح أعد قائمة فاضية.
{items}
أعد JSON فقط: {{"hooks": ["جملة بحد أقصى 10 كلمات"]}} بحد أقصى 4 جمل، وكل جملة عن موضوع مختلف."""


def load_search_trends(limit=20):
    """What people in Saudi Arabia are searching on Google right now (trendspyg RSS, geo SA), turned into nameless
    everyday hooks. Politics, royalty, religion, real people and bad news are dropped by word filter + model filter.
    Any failure means no hooks; the episode is made the same way without them."""
    try:
        import trendspyg
        rows = trendspyg.download_google_trends_rss(geo="SA", include_images=False, include_articles=True,
                                                    max_articles_per_trend=1, cache=False) or []
    except Exception as e:  # noqa: BLE001 - optional source
        event("search_trends", "trendspyg", False, e)
        return [], 0
    items = []
    for r in rows[:limit]:
        t = str(r.get("trend", "")).strip()
        arts = r.get("news_articles") or []
        head = str(arts[0].get("headline", "")).strip() if arts and isinstance(arts[0], dict) else ""
        both = f"{t} {head}"
        if not t or unsafe(both) or BLOCK_WORDS.search(both):
            continue
        items.append(f"- {t}" + (f" ({head})" if head else ""))
    if not items:
        event("search_trends", "trendspyg", True, f"{len(rows)} trends, 0 usable")
        return [], len(rows)
    for model in CHAT_MODELS:
        try:
            txt = ms_chat(model, SEARCH_PROMPT.format(items="\n".join(items)), 0.3, 400)
            m = re.search(r"\{.*\}", txt, flags=re.S)
            hooks = json.loads(m.group(0)).get("hooks", []) if m else []
            hooks = [h.strip() for h in hooks if isinstance(h, str) and 4 <= len(h.strip()) <= 80
                     and not unsafe(h) and not BLOCK_WORDS.search(h) and not re.search(r"[A-Za-z]", h)][:4]
            event("search_trends", model, True, f"{len(rows)} trends, {len(hooks)} hooks")
            return hooks, len(rows)
        except Exception as e:  # noqa: BLE001 - failover to the next model, then give up quietly
            event("search_trends", model, False, e)
    return [], len(rows)


def make_idea(cal, kind, hist, seed=None, formula=None):
    """One new idea that is not a repeat of any past episode (checked against the whole history, not just the prompt)."""
    if kind == "custom":
        return {"idea": os.environ["TOPIC"].strip(), "audience": "all", "similar": 0.0, "source": "manual"}
    kname, _, krules = kind_info(kind)
    recent = "\n".join(f"- {h['title']}" + (f" | {h['idea']}" if h["idea"] else "") for h in hist[:150]) or "- (لا يوجد)"
    past = [h["idea"] for h in hist if h["idea"]] + [h["title"] for h in hist if h["title"]]
    trends, n_trends = load_trends()
    hooks, _ = load_search_trends()
    search = "\n".join(f"- {h}" for h in hooks) or "- (لا يوجد)"
    rejected, best = [], None
    chain, i = writers(light=True), 0
    for attempt in range(len(chain) + 4):
        while i < len(chain) and dead_writer(*chain[i]):
            i += 1
        if i >= len(chain):
            break
        src, model = chain[i]
        try:
            txt = write_text(src, model, IDEA_PROMPT.format(
                kind_name=kname, kind_rules=krules, calendar=calendar_line(cal), history=recent, trends=trends, search=search,
                seed=(seed.get("note") or f"عناصر هذي الحلقة (لازم تدخل في الفكرة بشكل طبيعي): المكان: {seed['place']}، "
                      f"الشي أو الكائن: {seed['thing']}، نوع القلبة: {seed['twist']}.") if seed else "",
                rejected=("وهذي أفكار رفضناها لأنها مكررة، لا تقترب منها:\n" + "\n".join(f"- {r}" for r in rejected))
                if rejected else "",
                reference=(f"مرجع هالأسبوع: مقطع ناجح جداً بدأ بـ «{formula['opening']}». سو نسخة أصلية من نفس نوع الدهشة "
                           f"وطريقة الطرح على موضوعنا فوق، بدون نسخ كلامه أو موضوعه.\n") if formula and formula.get("opening")
                else ""), temperature=1.0, max_tokens=600)
            m = re.search(r"\{.*\}", txt, flags=re.S)
            d = json.loads(m.group(0)) if m else {}
            idea = str(d.get("idea", "")).strip()
            if not 15 <= len(idea) <= 260:
                raise ValueError(f"idea length {len(idea)}")
            bad = unsafe(idea)
            if bad:
                rejected.append(idea)
                event("idea", model, False, f"unsafe: {bad}")
                log("idea unsafe, rejected:", bad, idea[:80])
                continue
            aud = d.get("audience") if d.get("audience") in AUDIENCE else "all"
            sim = max([similarity(idea, p) for p in past] or [0.0])
            event("idea", model, True, f"similar {sim:.2f}")
            cand = {"idea": fix_names(idea), "audience": aud, "similar": round(sim, 2), "source": model, "trends": n_trends,
                    "search": hooks}
            if best is None or sim < best["similar"]:
                best = cand
            if sim < 0.6:
                return cand
            rejected.append(idea)
            log("idea too close to an old one", f"{sim:.2f}", idea[:80])
        except Exception as e:  # noqa: BLE001 - failover on any source error
            event("idea", model, False, e)
            log("idea fail", model, str(e)[:160])
            i += 1
    if best:
        return best
    raise RuntimeError("no idea from any Gemini writer")


NAME_FIX = {"كيتي": "كيكي", "كيكى": "كيكي", "كيكيّ": "كيكي", "زوزوو": "زوزو", "زوزي": "زوزو"}


def fix_names(text):
    for bad, good in NAME_FIX.items():
        text = re.sub(rf"(?<!\w){bad}(?!\w)", good, text)
    return text


def parse_story(text, kind="fact"):
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.S)
    m = re.search(r"\{.*\}", text, flags=re.S)
    if not m:
        raise ValueError("no JSON in reply")
    st = json.loads(m.group(0))
    shots = st.get("shots") or []
    a, b, lo, hi, _ = LENGTHS.get(kind, LENGTHS["fact"])
    if not (a - 1 <= len(shots) <= b + 1):
        raise ValueError(f"bad shot count {len(shots)}")
    for s in shots:
        s["speaker"] = "kiki" if "kiki" in str(s.get("speaker", "")).lower() or "كيكي" in str(s.get("speaker", "")) else "zuzu"
        s["line"] = fix_names(str(s.get("line", "")))
        if not s["line"].strip() or not str(s.get("scene", "")).strip():
            raise ValueError("empty line/scene")
        if re.search(r"[A-Za-z]", s["line"]):
            raise ValueError("latin letters in a line")
    words = sum(len(s["line"].split()) for s in shots)
    if not (lo - 4 <= words <= hi + 8):
        raise ValueError(f"word count {words} out of range")
    st["title"] = fix_names(re.sub(r"\s+", " ", str(st.get("title") or "")).strip())
    if not 4 <= len(st["title"]) <= 70 or re.search(r"[A-Za-z]", st["title"]):
        raise ValueError("bad title")
    st["outfits"] = clean_outfits(st.get("outfits"))
    try:
        st["punch"] = min(max(int(st.get("punch") or 6), 1), len(shots))
    except (TypeError, ValueError):
        st["punch"] = min(6, len(shots))
    st["reaction"] = st.get("reaction") if st.get("reaction") in REACTIONS else "idea"
    return st


OUTFIT_BAN = re.compile(r"\b(flag|flags|emblem|logo|logos|brand|text|letters|writing|slogan|word|words|number|bikini|swimsuit|"
                        r"crop top|sleeveless|mini ?skirt|short skirt)\b", re.I)


def clean_outfits(o):
    """Episode clothes from the story model; anything missing, odd, non-English, immodest or carrying a flag/logo/text
    falls back to the character's usual clothes so the picture always stays safe and recognisable."""
    o = o if isinstance(o, dict) else {}
    out = {}
    for k in ("kiki", "zuzu"):
        v = re.sub(r"\s+", " ", str(o.get(k) or "")).strip().strip(".")
        ok = 8 <= len(v) <= 220 and not re.search(r"[\u0600-\u06FF]", v) and not OUTFIT_BAN.search(v) and not unsafe(v)
        out[k] = v if ok else DEFAULT_OUTFITS[k]
    return out


# Titles follow one fixed formula per kind, like the long-form channel studied on 2026-12-24 (Murph: "X tastes like Y.
# So why don't we eat it?" — a known fact, then the contradiction as a question). Owner approved 2026-12-24.
TITLE_RULES = {
    "fact": "عنوان قصير بصيغة تناقض ثم سؤال: ميزة أو حقيقة صحيحة عنه ثم «طيب ليش …؟» أو «ليش ما … مع إنّ …؟» "
            "(مثل: البطة تبيض أكثر من الدجاجة… طيب ليش ما نشوف بيضها؟)، بدون حرق الجواب",
    "make": "عنوان قصير بصيغة: شي نشوفه أو نستخدمه كل يوم ثم سؤال عن صنعه (مثل: نشربه كل يوم… طيب كيف يتصنع؟)، بدون حرق الجواب",
    "riddle": "عنوان لغز قصير يتحدى المشاهد بدون اسم الجواب (مثل: حيوان ينام وعين مفتوحة… عرفته؟)",
    "game": "عنوان قصير: اسم اللعبة ثم سؤال يثير الفضول عنها (مثل: اللعبة اللي الكل يلعبها الحين… وش سرها؟)، بدون حرق المعلومة",
    "truefalse": "عنوان قصير بصيغة: المعلومة الشائعة ثم «صح ولا غلط؟» (مثل: السمكة الذهبية تنسى بعد 3 ثواني… صح ولا غلط؟)، "
                 "بدون حرق الجواب",
}
TITLE_DEFAULT = "عنوان قصير يثير الفضول (سؤال أو حقيقة صادمة) بدون حرق الجواب"

FIRST_SHOT = {
    "fact": "مشهد اللقطة الأولى يُظهر الشي المدهش نفسه (الحيوان أو الكائن أو الشي أو لحظة الحكاية) كبير وقريب وواضح ووسط حركة ويملى أغلب الصورة، وزوزو وكيكي أصغر في طرفها مندهشين بتعابير قوية.",
    "riddle": "مشهد اللقطة الأولى يُظهر كيكي تطرح اللغز بحماس وزوزو يفكر بتعبير قوي، مع تلميحة غامضة (ظل أو أثر أو بيته)، بدون ما يظهر الجواب نفسه.",
    "truefalse": "مشهد اللقطة الأولى يُظهر الشي اللي تدور عليه المعلومة كبير وواضح ويملى أغلب الصورة، وكيكي ترفع إصبعها بسؤال وزوزو يفكر بحماس في طرفها.",
    "game": "مشهد اللقطة الأولى: زوزو وكيكي متحمسين قدام شاشة لعب كبيرة ملونة تضوي ووجوههم مندهشة، بدون أي شخصية أو شعار أو اسم لعبة حقيقية في الصورة.",
}


def make_story(plan):
    """plan: kind, idea, audience, calendar, hook (opening type), seed_note, reference, formula."""
    kind = plan["kind"]
    kname, _, krules = kind_info(kind)
    if plan.get("seed_note"):
        krules = krules + "\n" + plan["seed_note"]
    a, b, lo, hi, sec = LENGTHS.get(kind, LENGTHS["fact"])
    prompt = STORY_PROMPT.format(
        kind_name=kname, kind_rules=krules, idea=plan["idea"], audience_rules=AUDIENCE[plan["audience"]],
        calendar=plan["calendar"], tone_rules=TONES.get(kind, FACT_TONE), hook_rule=HOOKS[plan.get("hook", "result")][2],
        first_shot_rule=FIRST_SHOT.get(kind, FIRST_SHOT["fact"]), title_rule=TITLE_RULES.get(kind, TITLE_DEFAULT),
        length_rule=(f"من {a} إلى {b} لقطات، كل لقطة يتكلم فيها شخص واحد فقط سطر واحد من 5 إلى 11 كلمة، "
                     f"والمجموع الكلي للكلام بين {lo} و{hi} كلمة حتى تكون الحلقة قرابة {sec} ثانية."),
        formula_rule=(f"استلهم بناء الحلقة وإيقاعها (مو موضوعها) من هذي الوصفة اللي استخرجناها من مشاهدة شورتس ضاربة هالأسبوع:\n"
                      f"{plan['formula']}\n") if plan.get("formula") else "")
    ref = plan.get("reference") or ""
    reference = (f"هذا النص الموسوعي اللي أخذنا منه المعلومة (بالإنجليزي)، وأي معلومة في الحلقة لازم تكون موجودة فيه:\n{ref[:4500]}\n"
                 if ref else "")
    last, avoid, rewrites = None, [], 0
    for src, model in writers():
        if dead_writer(src, model):
            continue
        for attempt in range(2):
            try:
                again = ("\nكتابات سابقة لهذي الحلقة انرفضت بسبب: " + "، ".join(avoid) +
                         ". لا تكررها لا في الكلام ولا في العنوان ولا في وصف المشاهد بالإنجليزي.") if avoid else ""
                st = parse_story(write_text(src, model, prompt + again, temperature=0.8), kind)
                st.setdefault("setting", "a bright cozy Saudi family home, rich detailed background")
                rv_model = LIGHT_MODEL if LIGHT_MODEL not in _GEM_SKIP else model
                rv = write_text(src, rv_model, REVIEW_PROMPT.format(story=json.dumps(st, ensure_ascii=False), reference=reference,
                                                                 hook_keep=HOOK_KEEP.get(plan.get("hook"), ""),
                                                                 ref_rule=" وموجودة في النص الموسوعي فوق" if ref else ""),
                                temperature=0.3)
                fixed = parse_story(rv, kind)
                reject = re.sub(r"\s+", " ", str(fixed.get("reject") or "")).strip(" .\"'")
                if len(reject) > 3 and not re.fullmatch(r"(لا|لا يوجد|لايوجد|فاضي|لا شيء|لا شي|none|null|no|ok)", reject, re.I):
                    raise ValueError(f"against our beliefs or customs: {reject[:160]}")
                if len(fixed["shots"]) == len(st["shots"]):
                    for x, y in zip(st["shots"], fixed["shots"]):
                        x["line"] = y["line"]
                    new_scene = str(fixed["shots"][0].get("scene") or "").strip()
                    if 20 <= len(new_scene) <= 600 and not re.search(r"[\u0600-\u06FF]", new_scene):
                        st["shots"][0]["scene"] = new_scene
                    st["title"] = fixed.get("title") or st["title"]
                hooks = [h for h in (fixed.get("hooks") or []) if isinstance(h, dict) and h.get("line")][:6]
                st["hooks"] = [{"line": str(h["line"])[:120], "score": h.get("score")} for h in hooks]
                try:
                    st["hook_pick"] = int(fixed.get("hook_pick"))
                except (TypeError, ValueError):
                    st["hook_pick"] = None
                bad = unsafe(" ".join([st["title"], st.get("setting", "")] + [x["line"] + " " + x["scene"] for x in st["shots"]]))
                if bad:
                    raise ValueError(f"unsafe script: {bad}")
                odd = not_saudi(" ".join([st["title"]] + [x["line"] for x in st["shots"]]))
                if odd:
                    raise ValueError(f"non-Saudi or rude word: {odd}")
                checker = ""
                if kind in INFO_KINDS:
                    checker, probs = fact_check(st, plan, model)
                    if probs:
                        rewrites += 1
                        why = "، ".join(("العنوان" if str(p.get("line")) == "-1" else f"السطر {p.get('line')}") + ": " +
                                        re.sub(r"\s+", " ", str(p["why"])).strip()[:140] for p in probs[:4])
                        event("factcheck", checker, False, why)
                        raise ValueError(f"facts not confirmed: {why}")
                    event("factcheck", checker, True, f"all lines confirmed after {rewrites} rewrites")
                log("story OK", model, "| reviewed" + (f" and fact-checked by {checker}" if checker else ""), "| opening",
                    st.get("hook_pick"), "of", len(st["hooks"]), "|", st["title"])
                event("story", model, True, f"opening {st.get('hook_pick')} of {len(st['hooks'])}")
                st["source"] = model
                st["factcheck"] = {"model": checker, "rewrites": rewrites} if checker else None
                return st
            except Exception as e:  # noqa: BLE001 - failover on any source error
                last = f"{model}: {e}"
                log("story fail", last[:200])
                event("story", model, False, e)
                why = re.match(r"(unsafe script|non-Saudi or rude word|against our beliefs or customs|facts not confirmed): (.+)",
                               str(e))
                if why and why.group(2) not in avoid:
                    avoid.append(why.group(2))
                if model in _GEM_SKIP:
                    break
    raise RuntimeError(f"no story passed with any Gemini writer: {last}")


FIRE_WORDS = re.compile(r"\b(fire|fires|campfire|campfires|bonfire|bonfires|firepit|fireplace|fireplaces|flame|flames|flaming|ember|embers|"
                        r"coal|coals|blaze|heater|heaters|brazier|hearth|firewood)\b", re.I)
FIRE_FAR = ("Far away in the distant background, beside a small tent on the horizon, a tiny campfire glows; Kiki and Zuzu "
            "are in the foreground on a carpet, many meters away from it, with open sand between them.")
_F = FIRE_WORDS.pattern[3:-3]                                   # the fire words without the \b( )\b around them
_FIRE_AS = re.compile(r",?\s*\b(?:as|while|with|where)\s+[^,.;!?]*?\b(?:" + _F + r")\b[^,.;!?]*", re.I)
_FIRE_AT = re.compile(r",?\s*\b(?:by|near|beside|around|next to|in front of|close to|toward|towards|at|over|on|from|in|into)"
                      r"\s+(?:(?:the|a|an|his|her|their|its)\s+)?(?:[\w-]+\s+){0,3}?(?:" + _F + r")\b"
                      r"(?:\s+(?:glow|light|pit|area|side))?", re.I)


def fire_off(text):
    """The text without anything about fire: "by the campfire"-like phrases and "as the fire crackles"-like clauses go
    first, then any clause still naming fire (a whole sentence when the fire is its subject)."""
    t = _FIRE_AS.sub("", _FIRE_AT.sub("", str(text or "")))
    keep = []
    for sent in re.split(r"(?<=[.!?;])\s+", t):
        parts = re.split(r",\s*", sent)
        if parts and FIRE_WORDS.search(parts[0]):
            continue
        sent = ", ".join(c for c in parts if c.strip() and not FIRE_WORDS.search(c))
        if sent.strip(" .,;"):
            keep.append(sent.strip())
    out = re.sub(r"\s+([,.;!?])", r"\1", " ".join(keep))
    return re.sub(r"\s{2,}", " ", out).strip()


def fire_away(shots, setting):
    """What the picture model gets. It ignores "far" and draws a fire named in a shot right beside the children, so every
    fire phrase leaves the shot descriptions and the setting, and when the episode has fire it comes back once, in the
    setting, as a tiny campfire far away beside a tent. Returns (shots, setting, had_fire)."""
    had = bool(FIRE_WORDS.search(str(setting or ""))) or any(FIRE_WORDS.search(str(x.get("scene") or "")) for x in shots)
    if not had:
        return shots, setting, False
    out = [dict(x, scene=fire_off(x.get("scene")) or "Kiki and Zuzu sit together on a carpet, talking with lively faces")
           for x in shots]
    place = fire_off(setting) or "A Saudi desert at night under a starry sky"
    return out, place.rstrip(" .") + ". " + FIRE_FAR, True


# ---------------------------------------------------------------- images
# The first frame decides the swipe: in the studio numbers of 2026-12-29 every Short opened on the same picture (the two
# children on a carpet at a winter camp) and half the viewers swiped at once. The first image now gives the frame to the
# subject itself; the children are smaller at the side.
FIRST_FRAME = ("Composition: the main subject of the action is the hero of this image, big, bright, close and filling most "
               "of the frame; the two children are smaller at the lower side, reacting with amazement.")


def scene_prompt(shot, setting, outfits=None, first=False):
    wear = outfits or DEFAULT_OUTFITS
    who = [f"{CHARS[k]}, wearing {wear[k]}" for k in ("kiki", "zuzu")]
    return (f"{STYLE} Two characters together in the same scene, full detailed background (not plain, not white). "
            f"{who[0]}. {who[1]}. Both keep exactly these clothes. Setting: {setting}. Action: {shot['scene']}"
            + (f" {FIRST_FRAME}" if first else ""))


def images_modelscope(shots, seed, folder, setting, outfits=None):
    tasks = {}
    for i, s in enumerate(shots):
        j = ms_req("POST", "v1/images/generations",
                   {"model": IMG_MODEL, "prompt": scene_prompt(s, setting, outfits, first=i == 0), "size": "768x1344",
                    "seed": seed},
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


def images_cloudflare(shots, seed, folder, setting, outfits=None):
    acc, tok = os.environ.get("CF_ACCOUNT_ID"), os.environ.get("CF_API_TOKEN")
    if not (acc and tok):
        raise RuntimeError("cloudflare not configured")
    out = []
    for i, s in enumerate(shots):
        url = f"https://api.cloudflare.com/client/v4/accounts/{acc}/ai/run/@cf/black-forest-labs/flux-2-klein-9b"
        bnd = "zkboundary7"
        fields = {"prompt": scene_prompt(s, setting, outfits, first=i == 0), "width": "768", "height": "1344", "seed": str(seed)}
        body = b"".join(f"--{bnd}\r\nContent-Disposition: form-data; name=\"{k}\"\r\n\r\n{v}\r\n".encode() for k, v in fields.items())
        body += f"--{bnd}--\r\n".encode()
        req = urllib.request.Request(url, data=body, method="POST", headers={
            "Authorization": f"Bearer {tok}", "Content-Type": f"multipart/form-data; boundary={bnd}"})
        use("cloudflare")
        with urllib.request.urlopen(req, timeout=120) as r:
            j = json.load(r)
        p = os.path.join(folder, f"shot{i:02d}.png")
        with open(p, "wb") as f:
            f.write(base64.b64decode(j["result"]["image"]))
        out.append(p)
        log(f"image {i} OK (cloudflare)")
    return out


def make_images(shots, folder, setting, outfits=None):
    seed = int(datetime.datetime.now(RIYADH).strftime("%Y%m%d")) % 2_000_000_000
    shots, setting, had_fire = fire_away(shots, setting)
    if had_fire:
        event("images", "engine", True, "fire moved out of the shots: a tiny campfire far away beside the tent")
    last = None
    for name, fn in (("modelscope", images_modelscope), ("cloudflare", images_cloudflare)):
        try:
            out = fn(shots, seed, folder, setting, outfits)
            event("images", name, True)
            return out, name
        except Exception as e:  # noqa: BLE001
            last = f"{name}: {e}"
            log("images fail", last[:200])
            event("images", name, False, e)
    raise RuntimeError(f"all image sources failed: {last}")


# ---------------------------------------------------------------- voices
GEM_URL = "https://generativelanguage.googleapis.com/v1beta/interactions"
GEM_TTS_MODELS = [m.strip() for m in os.environ.get(
    "GEM_TTS_MODELS", "gemini-3.8-flash-tts,gemini-3.8-flash-lite-tts").split(",") if m.strip()]
GEM_VOICES = {"kiki": ("Kiki", "Leda", "Saudi Arabic dialect, cheerful little 7-year-old girl, playful and lively, brisk pace"),
              "zuzu": ("Zuzu", "Puck", "Saudi Arabic dialect, curious little 7-year-old boy, excited, brisk pace")}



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


def approx_words(text, a, b):
    ws = text.split()
    weights = [max(len(re.sub(r"[^\w]", "", w)), 1) + 1.5 for w in ws]
    tot, t, out = sum(weights), a, []
    for w, k in zip(ws, weights):
        d = (b - a) * k / tot
        out.append((t, t + d, w))
        t += d
    return out


# Exact word timings by forced alignment of the known script against the voice (wav2vec2 Arabic CTC model +
# torchaudio forced_align), so each caption word appears the moment it is spoken. Falls back to approx_words.
ALIGN_MODEL = os.environ.get("ALIGN_DIR") or "jonatasgrosman/wav2vec2-large-xlsr-53-arabic"
_ALIGNER = None


def _aligner():
    global _ALIGNER
    if _ALIGNER is None:
        from transformers import Wav2Vec2ForCTC, Wav2Vec2Processor, logging as tf_logging
        tf_logging.set_verbosity_error()
        proc = Wav2Vec2Processor.from_pretrained(ALIGN_MODEL)
        model = Wav2Vec2ForCTC.from_pretrained(ALIGN_MODEL).eval()
        _ALIGNER = (proc, model)
    return _ALIGNER


def align_words(text, wav_path, a, b, pad=0.2):
    """Word (start, end, word) times inside [a, b] seconds of wav_path; any failure returns approx_words."""
    try:
        import soundfile as sf
        import torch
        import torchaudio.functional as F
        proc, model = _aligner()
        audio, sr = sf.read(wav_path, dtype="float32")
        if audio.ndim > 1:
            audio = audio.mean(1)
        s0, s1 = max(0.0, a - pad), min(len(audio) / sr, b + pad)
        x = torch.from_numpy(audio[int(s0 * sr):int(s1 * sr)].copy())
        if sr != 16000:
            x = F.resample(x, sr, 16000)
        with torch.inference_mode():
            em = torch.log_softmax(model(x[None]).logits, -1)
        vocab = proc.tokenizer.get_vocab()
        words = text.split()
        keep = ["".join(c for c in w if c in vocab and c != "|") for w in words]
        idx = [i for i, w in enumerate(keep) if w]
        if not idx:
            raise ValueError("no alignable letters")
        toks = []
        for n, i in enumerate(idx):
            toks += [vocab[c] for c in keep[i]]
            if n < len(idx) - 1:
                toks.append(vocab["|"])
        if em.shape[1] < len(toks):
            raise ValueError("audio too short for text")
        ali, scores = F.forced_align(em, torch.tensor([toks], dtype=torch.int32), blank=vocab["<pad>"])
        spans = F.merge_tokens(ali[0], scores[0].exp())
        sec = x.shape[0] / 16000 / em.shape[1]
        times, k = {}, 0
        for n, i in enumerate(idx):
            m = len(keep[i])
            ws = spans[k:k + m]
            times[i] = (s0 + ws[0].start * sec, s0 + ws[-1].end * sec)
            k += m + (1 if n < len(idx) - 1 else 0)
        out, last = [], (a, a)
        for i, w in enumerate(words):
            t = times.get(i)
            if t is None:                       # a word with no letters (emoji, punctuation): stick it to the previous one
                t = (last[1], last[1] + 0.05)
            out.append((round(t[0], 3), round(max(t[1], t[0] + 0.06), 3), w))
            last = t
        return out
    except Exception as e:  # noqa: BLE001 - timing is cosmetic; the episode never fails because of it
        log("align fallback:", str(e)[:120])
        return approx_words(text, a, b)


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


def gemini_dialogue(shots, path, model):
    key = os.environ.get("GEMINI_KEY")
    if not key:
        raise RuntimeError("GEMINI_KEY missing")
    content = [{"type": "text", "text": s["line"], "annotations": [{
        "type": "speech_metadata", "speaker": GEM_VOICES[s["speaker"]][0], "style": GEM_VOICES[s["speaker"]][2]}]}
        for s in shots]
    body = {"model": model, "input": [{"type": "user_input", "content": content}], "response_format": {"type": "audio"},
            "generation_config": {"speech_config": {"speakers": [
                {"speaker": v[0], "voice": v[1]} for v in GEM_VOICES.values()]}}}
    req = urllib.request.Request(GEM_URL, data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json", "x-goog-api-key": key})
    use("gemini_tts")
    use("gemini:" + model)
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


def gemini_voice(shots, path):
    """One recording of the whole dialogue: each TTS model gets three tries with a pause after a busy answer
    (429/500/503); 400/403/404 moves straight to the next model. Returns the model that answered."""
    last = "no TTS model"
    for model in GEM_TTS_MODELS:
        for attempt in range(3):
            try:
                gemini_dialogue(shots, path, model)
                return model
            except Exception as e:  # noqa: BLE001 - try again, then the next model
                last = f"{model}: {e}"
                log("voices fail via", last[:200])
                event("voices", model, False, e)
                if not re.search(r"HTTP (429|500|502|503|504)|timed out|returned no audio", str(e)):
                    break
                time.sleep(20 * (attempt + 1))
    raise RuntimeError(f"no Gemini voice: {last}")


def make_voices(shots, folder, lead=0.12):
    """Returns (segments, total, audio_path, source). Gemini TTS only: one request per episode with the two Saudi
    voices the owner chose (Leda for Kiki, Puck for Zuzu, as on his channel Ranked). NAMAA (only 71% of its words
    understood) and Microsoft's edge voices (MSA accent, thin) were rejected, so without a Gemini voice the episode
    is not made and the slot is tried again on the next tick."""
    path = os.path.join(folder, "dialogue.wav")
    model = gemini_voice(shots, path)
    spans, dur = split_dialogue(path, shots)
    segments = []
    for i, (s, (a, b)) in enumerate(zip(shots, spans)):
        t0 = 0.0 if i == 0 else lead + (spans[i - 1][1] + a) / 2
        segments.append({"speaker": s["speaker"], "audio": path, "off": lead, "t0": t0,
                         "words": align_words(s["line"], path, a, b)})
    total = lead + dur + 0.5
    for i, seg in enumerate(segments):
        seg["t1"] = segments[i + 1]["t0"] if i + 1 < len(segments) else total
    log(f"voices OK via {model} ({dur:.1f}s)")
    event("voices", "gemini", True, model)
    return segments, total, build_audio(segments, folder, total), "gemini"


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


# Captions: Tajawal Black (Google Fonts, SIL OFL 1.1, assets/fonts/OFL-Tajawal.txt), white with a solid black outline and
# soft shadow, the word being spoken in the speaker's color, the clean high-contrast look of the Arabic Shorts that
# outperform (Lalezar with colored fill and a white rim read badly on small phone screens).
FONT = "Tajawal Black"
ACCENT = {"kiki": "#FFD21F", "zuzu": "#5BF27A"}
NAME_AR = {"kiki": "كيكي", "zuzu": "زوزو"}
CAP_X, CAP_Y = 540, 1470
# A caption shows a whole phrase (up to two rows of about 16 letters) from its first word until the next phrase starts,
# with the word being said in the speaker's color, so a child has time to read it (2026-12-23: two words at a time
# flashed by too fast to read).
CAP_SIZE, CAP_ROW, CAP_ROWS, CAP_HOLD = 104, 16, 2, 0.45


def sticker(start, end, style, pos, tags, text, layer=1):
    """One caption line: the style's black outline and shadow, placed at pos (center)."""
    return [f"Dialogue: {layer},{ass_time(start)},{ass_time(end)},{style},,0,0,0,,{{\\an5\\pos({pos[0]},{pos[1]}){tags}}}{text}"]


def _rows(words):
    """One row if the words fit CAP_ROW letters, else the two most even rows (None when even two rows do not fit)."""
    if len(" ".join(words)) <= CAP_ROW:
        return [words]
    best = None
    for i in range(1, len(words)):
        a, b = " ".join(words[:i]), " ".join(words[i:])
        if len(a) <= CAP_ROW and len(b) <= CAP_ROW and (best is None or max(len(a), len(b)) < best[0]):
            best = (max(len(a), len(b)), [words[:i], words[i:]])
    return best[1] if best else None


def caption_chunks(words):
    """Splits a line's words into the fewest phrases that each fit CAP_ROWS rows, as even as possible (a one-word phrase
    only when nothing else fits). Returns [(index of the first word, [[row words], ...]), ...]."""
    n = len(words)
    for c in range(1, n + 1):
        best = None
        for cuts in itertools.combinations(range(1, n), c - 1):
            edges = (0,) + cuts + (n,)
            parts = [words[edges[i]:edges[i + 1]] for i in range(c)]
            rows = [_rows(p) for p in parts]
            if any(r is None for r in rows):
                continue
            score = (sum(1 for p in parts if len(p) == 1 and n > 1), max(len(" ".join(p)) for p in parts))
            if best is None or score < best[0]:
                best = (score, edges, rows)
        if best:
            return [(best[1][i], r) for i, r in enumerate(best[2])]
    return [(i, [[w]]) for i, w in enumerate(words)]


def build_ass(segments, title, path):
    head = f"""[Script Info]
ScriptType: v4.00+
PlayResX: {W}
PlayResY: {H}
WrapStyle: 0
ScaledBorderAndShadow: yes

[V4+ Styles]
Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding
Style: Cap,{FONT},{CAP_SIZE},&H00FFFFFF,&H00FFFFFF,&H00000000,&H96000000,0,0,0,0,100,100,0,0,1,8,3,5,60,60,0,-1
Style: Name,{FONT},64,&H00FFFFFF,&H00FFFFFF,&H00000000,&H96000000,0,0,0,0,100,100,0,0,1,6,2,5,60,60,0,-1
Style: Title,{FONT},92,&H004DE1FF,&H004DE1FF,&H00000000,&H96000000,0,0,0,0,100,100,0,0,1,7,3,5,70,70,0,-1

[Events]
Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text
"""
    ev = []
    pop = "\\fscx30\\fscy30\\frz-6\\t(0,140,\\fscx118\\fscy118\\frz2)\\t(140,260,\\fscx100\\fscy100\\frz0)"
    ev += sticker(0.15, 3.0, "Title", (540, 330), f"\\fad(0,280){pop}", ass_escape(title))
    gi = 0
    white = bgr("#FFFFFF")
    firsts = [seg["off"] + seg["words"][0][0] if seg["words"] else None for seg in segments]
    for si, seg in enumerate(segments):
        accent = bgr(ACCENT[seg["speaker"]])
        words = [(a, b, clean_word(w)) for a, b, w in seg["words"]]
        words = [x for x in words if x[2]]
        if not words:
            continue
        nxt = next((t for t in firsts[si + 1:] if t is not None), None)      # the next line's first word
        hold = seg["off"] + words[-1][1] + CAP_HOLD
        hold = min(hold, nxt - 0.02) if nxt is not None else hold
        ev += sticker(seg["off"] + words[0][0] - 0.05, hold, "Name",
                      (CAP_X, CAP_Y - 190), f"\\1c{accent}\\fad(120,120)", NAME_AR[seg["speaker"]])
        for chunk in caption_chunks([w for _, _, w in words]):
            k0, rows = chunk
            n = sum(len(r) for r in rows)
            grp = words[k0:k0 + n]
            tilt = -3 if gi % 2 else 3
            gi += 1
            later = k0 + n < len(words)
            stop = seg["off"] + words[k0 + n][0] if later else hold
            for j, (a, b, _) in enumerate(grp):
                start = seg["off"] + a
                end = seg["off"] + grp[j + 1][0] if j + 1 < len(grp) else stop
                lines, m = [], 0
                for r in rows:
                    cells = []
                    for w in r:
                        cells.append(f"{{\\1c{accent}}}{ass_escape(w)}{{\\1c{white}}}" if m == j else ass_escape(w))
                        m += 1
                    lines.append(" ".join(cells))
                text = "\\N".join(lines)
                if j == 0:
                    anim = (f"\\fscx70\\fscy70\\frz{tilt}\\t(0,120,\\fscx106\\fscy106\\frz0)"
                            f"\\t(120,220,\\fscx100\\fscy100)")
                else:
                    anim = ""
                fade = "\\fad(0,120)" if j == len(grp) - 1 else ""
                ev += sticker(start, end, "Cap", (CAP_X, CAP_Y), f"\\1c{white}{anim}{fade}", text)
    with open(path, "w", encoding="utf-8") as f:
        f.write(head + "\n".join(ev) + "\n")


# ---------------------------------------------------------------- talking mouths (LivePortrait lip retargeting)
HERE = os.path.dirname(os.path.abspath(__file__))
FACE_MODEL = os.path.join(HERE, "assets", "models", "face_yunet.onnx")
LP_DIR = os.environ.get("LP_DIR", os.path.join(HERE, "LivePortrait"))
LIP_RATIOS = (0.0, 0.15, 0.3, 0.45, 0.6)  # mouth-open levels rendered per shot (0 = closed)
_LP = None


def _speaker_face(img, speaker):
    return _owners(img).get(speaker)


def _face_candidates(img):
    """Every face both detectors see: LivePortrait's own InsightFace SCRFD (already loaded for the lips, and much
    stronger on cartoon faces) plus OpenCV YuNet. Each: box (x, y, w, h), the two eyes, the nose, the score."""
    out = []
    try:
        _, cropper, _ = _liveportrait()
        for f in cropper.face_analysis_wrapper.get(img, flag_do_landmark_2d_106=False, direction="large-small"):
            if f.kps is None:
                continue
            x0, y0, x1, y1 = (float(v) for v in f.bbox)
            k = np.asarray(f.kps, np.float32)
            out.append({"box": (x0, y0, x1 - x0, y1 - y0), "eyes": (tuple(map(float, k[0])), tuple(map(float, k[1]))),
                        "nose": tuple(map(float, k[2])), "score": float(f.det_score)})
    except Exception as e:  # noqa: BLE001 - YuNet below still works on its own
        log(f"insightface faces: {str(e)[:160]}")
    h, w = img.shape[:2]
    det = cv2.FaceDetectorYN.create(FACE_MODEL, "", (w, h), 0.35, 0.3, 50)
    _, fs = det.detect(img)
    for x in ([] if fs is None else fs):
        out.append({"box": tuple(float(v) for v in x[:4]), "eyes": ((float(x[4]), float(x[5])), (float(x[6]), float(x[7]))),
                    "nose": (float(x[8]), float(x[9])), "score": float(x[14])})
    return out


def _iou(a, b):
    iw = max(0.0, min(a[0] + a[2], b[0] + b[2]) - max(a[0], b[0]))
    ih = max(0.0, min(a[1] + a[3], b[1] + b[3]) - max(a[1], b[1]))
    return iw * ih / (a[2] * a[3] + b[2] * b[3] - iw * ih + 1e-6)


def _measure(img, gray, f):
    """bridge: dark share between the eyes (Zuzu's glasses bridge is black, Kiki has skin there); ring: dark share around
    the eyes (glasses rims; near 1 means hair or a dark object, not a face); skin: skin-coloured share around the nose;
    sat: median colour strength there (the characters' warm skin is strong, wool, lamps and sky are pale)."""
    (ax, ay), (bx, by) = f["eyes"]
    d = max(float(np.hypot(bx - ax, by - ay)), 4.0)
    cx, cy = (ax + bx) / 2, (ay + by) / 2
    br = gray[max(int(cy - 0.15 * d), 0):max(int(cy + 0.10 * d), 0), max(int(cx - 0.18 * d), 0):max(int(cx + 0.18 * d), 0)]
    bridge = float((br < 70).mean()) if br.size else 0.0
    x0, y0 = max(int(min(ax, bx) - 0.6 * d), 0), max(int(min(ay, by) - 0.6 * d), 0)
    sub = gray[y0:max(int(max(ay, by) + 0.35 * d), 0), x0:max(int(max(ax, bx) + 0.6 * d), 0)]
    ring = []
    if sub.size:
        yy, xx = np.mgrid[y0:y0 + sub.shape[0], x0:x0 + sub.shape[1]]
        for ex, ey in ((ax, ay), (bx, by)):
            r = np.hypot(xx - ex, yy - ey)
            m = (r > 0.30 * d) & (r < 0.52 * d) & (yy < ey + 0.25 * d)
            ring.append(float((sub[m] < 70).mean()) if m.any() else 0.0)
    nx, ny = f["nose"]
    rr = max(int(0.3 * d), 3)
    patch = img[max(int(ny - rr), 0):max(int(ny + rr), 0), max(int(nx - rr), 0):max(int(nx + rr), 0)]
    skin, sat = 0.0, 0.0
    if patch.size:
        hsv = cv2.cvtColor(patch, cv2.COLOR_BGR2HSV)
        hh, ss, vv = hsv[..., 0], hsv[..., 1], hsv[..., 2]
        skin = float((((hh <= 25) | (hh >= 165)) & (ss >= 35) & (ss <= 210) & (vv >= 90)).mean())
        sat = float(np.median(ss))
    f.update(bridge=bridge, ring=float(np.mean(ring)) if ring else 1.0, skin=skin, sat=sat, d=d)
    return f


def _faces(img):
    """Real character faces only: one box per face (best score), skin around the nose, eyes far enough apart,
    not a dark blob, and not tiny next to the biggest face."""
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    kept = []
    for f in sorted(_face_candidates(img), key=lambda c: -c["score"]):
        if all(_iou(f["box"], k["box"]) < 0.3 for k in kept):
            kept.append(_measure(img, gray, f))
    good = [f for f in kept if f["score"] >= 0.3 and f["skin"] >= 0.5 and f["sat"] >= 95 and f["d"] >= 0.2 * f["box"][2]
            and f["ring"] < 0.7]
    if good:
        big = max(f["box"][2] * f["box"][3] for f in good)
        good = [f for f in good if f["box"][2] * f["box"][3] >= 0.3 * big]
    for f in good:
        f["box"] = tuple(int(round(v)) for v in f["box"])
    return good


def _owners(img):
    """Who is who by the face itself, whatever the episode's clothes: Zuzu always wears big black glasses (dark bridge
    between the eyes), Kiki never does. Returns {"kiki": face, "zuzu": face} with whoever was found."""
    good = _faces(img)
    res = {}
    ks = sorted([f for f in good if f["bridge"] < 0.2], key=lambda f: -f["score"])
    zs = sorted([f for f in good if f["bridge"] >= 0.2 and f["ring"] >= 0.08], key=lambda f: -f["score"] * min(1.0, f["bridge"] / 0.4))
    if ks:
        res["kiki"] = ks[0]
    if zs:
        res["zuzu"] = zs[0]
    return res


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
            event("mouths", "liveportrait", False, f"shot {i}: {e}")
            out.append(None)
    ok = sum(1 for m in out if m)
    log(f"mouths ready: {ok}/{len(shots)}")
    missing = [i + 1 for i, m in enumerate(out) if not m]
    event("mouths", "liveportrait", ok > 0, f"{ok}/{len(shots)} shots" + (f", still shots: {missing}" if missing else ""))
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


# ---------------------------------------------------------------- punchline effects
# At the punchline: a 3D reaction emoji pops (Microsoft Fluent Emoji, MIT), the camera punches in with a short shake,
# a cartoon sound plays (BigSoundBank and Kenney Interface Sounds, CC0) and a short Kenney "pop" lands with the emoji.
# See assets/CREDITS.md.
ASSETS = os.path.join(os.path.dirname(os.path.abspath(__file__)), "assets")
REACTIONS = {
    "laugh": (["face_with_tears_of_joy", "rolling_on_the_floor_laughing", "grinning_squinting_face"],
              ["boing1", "boing2", "boing3", "planted", "k_scratch"]),
    "shock": (["astonished_face", "face_screaming_in_fear", "exploding_head", "face_with_open_mouth"],
              ["boing2", "block", "planted", "k_error", "k_scratch"]),
    "idea": (["light_bulb"], ["ding", "k_confirm", "k_question"]),
    "spooky": (["ghost"], ["spooky"]),
}
POP_SFX = "k_pop"
_EMOJI = {}


def punch_fx(story, segments):
    """Time and assets of the punchline effect, or None if anything is missing."""
    try:
        real = segments
        k = min(max(int(story.get("punch") or 6), 1), len(real)) - 1
        seg = real[k]
        if not seg["words"]:
            return None
        t = seg["off"] + seg["words"][-1][1] - 0.2
        emo, snd = REACTIONS.get(story.get("reaction"), REACTIONS["laugh"])
        rnd = random.Random(story.get("title", ""))
        e, a = os.path.join(ASSETS, "emoji", rnd.choice(emo) + ".png"), os.path.join(ASSETS, "sfx", rnd.choice(snd) + ".wav")
        if not (os.path.exists(e) and os.path.exists(a)):
            return None
        fx = {"t": round(t, 3), "emoji": e, "sfx": a, "reaction": story.get("reaction", "laugh")}
        pop = os.path.join(ASSETS, "sfx", POP_SFX + ".wav")
        if os.path.exists(pop):
            fx["pop"] = pop
        return fx
    except Exception as ex:  # noqa: BLE001 - effects are extra; never block an episode
        log("punch fx skipped:", str(ex)[:120])
        return None


def punch_camera(frame, dt):
    """Punch-in zoom (ease out, then settle) with a short shake, dt = seconds since the punchline."""
    if dt < 0 or dt > 0.9:
        return frame
    z = 1.0 + 0.12 * (np.sin(min(dt / 0.25, 1) * np.pi / 2) if dt < 0.25 else max(0.0, 1 - (dt - 0.25) / 0.65))
    sx = 14 * np.sin(dt * 70) * (1 - dt / 0.4) if dt < 0.4 else 0.0
    sy = 10 * np.cos(dt * 83) * (1 - dt / 0.4) if dt < 0.4 else 0.0
    m = np.float32([[z, 0, (1 - z) * W / 2 + sx], [0, z, (1 - z) * H / 2 + sy]])
    return cv2.warpAffine(frame, m, (W, H), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)


def overlay_emoji(frame, path, dt, size=300, center=(W - 230, 560)):
    """Emoji pops in with a springy overshoot, wobbles, then fades out; dt = seconds since the punchline."""
    if dt < 0 or dt > 1.4:
        return frame
    if path not in _EMOJI:
        _EMOJI[path] = cv2.imread(path, cv2.IMREAD_UNCHANGED)
    em = _EMOJI[path]
    if em is None or em.shape[2] != 4:
        return frame
    p = min(dt / 0.18, 1.0)
    scale = (1 - np.exp(-6 * p) * np.cos(2.5 * np.pi * p)) if dt < 0.5 else 1.0
    alpha = 1.0 if dt < 1.1 else max(0.0, 1 - (dt - 1.1) / 0.3)
    ang = 10 * np.sin(dt * 12) * np.exp(-dt * 2)
    s = size * max(scale, 0.05) / em.shape[1]
    m = cv2.getRotationMatrix2D((em.shape[1] / 2, em.shape[0] / 2), ang, s)
    m[0, 2] += center[0] - em.shape[1] / 2
    m[1, 2] += center[1] - em.shape[0] / 2
    warped = cv2.warpAffine(em, m, (W, H), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=(0, 0, 0, 0))
    a = warped[..., 3:4].astype(np.float32) / 255.0 * alpha
    return (frame.astype(np.float32) * (1 - a) + warped[..., :3].astype(np.float32) * a).astype(np.uint8)


def final_audio(audio_path, fx, total, out_path):
    """Voice + punchline sound (+ the emoji pop), then two-pass loudness normalisation to -14 LUFS (true peak -1.5 dB)."""
    inputs, graph = ["-i", audio_path], "[0:a]aresample=44100[v]"
    if fx:
        ms = int(fx["t"] * 1000)
        inputs += ["-i", fx["sfx"]]
        graph += f";[1:a]aresample=44100,volume=0.55,adelay={ms}|{ms}[s];[v][s]amix=inputs=2:normalize=0:duration=first[v]"
        if fx.get("pop"):
            pm = ms + 40  # the emoji reaches full size ~0.05 s after the punchline
            inputs += ["-i", fx["pop"]]
            graph += f";[2:a]aresample=44100,volume=0.45,adelay={pm}|{pm}[p];[v][p]amix=inputs=2:normalize=0:duration=first[v]"
    graph += f";[v]apad,atrim=0:{total:.3f}[m]"
    probe = subprocess.run(["ffmpeg", "-hide_banner", "-nostats", *inputs, "-filter_complex",
                            graph + ";[m]loudnorm=I=-14:TP=-1.5:LRA=11:print_format=json[o]", "-map", "[o]", "-f", "null", "-"],
                           capture_output=True, text=True)
    m = re.search(r"\{[^{}]*\"input_i\"[^{}]*\}", probe.stderr, flags=re.S)
    if m:
        j = json.loads(m.group(0))
        ln = (f"loudnorm=I=-14:TP=-1.5:LRA=11:measured_I={j['input_i']}:measured_TP={j['input_tp']}:"
              f"measured_LRA={j['input_lra']}:measured_thresh={j['input_thresh']}:offset={j['target_offset']}:linear=true")
    else:
        ln = "loudnorm=I=-14:TP=-1.5:LRA=11"
    subprocess.run(["ffmpeg", "-y", "-hide_banner", "-loglevel", "error", *inputs, "-filter_complex",
                    graph + f";[m]{ln},aresample=48000[o]", "-map", "[o]", "-c:a", "aac", "-b:a", "192k", out_path], check=True)
    return out_path


# ---------------------------------------------------------------- punch-first opening + hook check
# Shorts viewers decide in the first second. Every episode opens on its strongest moment (the punchline or climax with
# its emoji, sound and camera punch, cut from the finished episode itself, ~1.7 s), then a white flash and the episode
# from the start. itzjk/hookcheck (MIT) then measures the opening (motion in the first 1.5 s, sound onset, black or
# static start); if it rates the swipe risk high, the opening is cut once more from hookcheck's most active window.
HOOK_BEFORE, HOOK_AFTER = 1.2, 0.5
RISK_ORDER = {"low": 0, "medium": 1, "high": 2}
ENC_V = ["-c:v", "libx264", "-preset", "veryfast", "-crf", "18", "-pix_fmt", "yuv420p", "-colorspace", "bt709",
         "-color_primaries", "bt709", "-color_trc", "bt709", "-color_range", "tv"]


def hook_time(story, segments, fx):
    """Seconds into the episode of its strongest moment: the punch effect, else the end of the punch line."""
    if fx:
        return fx["t"]
    real = [sg for sg in segments if sg["words"]]
    k = min(max(int(story.get("punch") or len(real)), 1), len(real)) - 1
    return real[k]["off"] + real[k]["words"][-1][1] - 0.2


def add_cold_open(body, t, total, out, start=None):
    a = max(0.0, t - HOOK_BEFORE if start is None else start)
    length = round(min(HOOK_BEFORE + HOOK_AFTER, max(total - a, 0.6)), 3)
    co = out + ".open.mp4"
    subprocess.run(["ffmpeg", "-y", "-hide_banner", "-loglevel", "error", "-ss", f"{a:.3f}", "-i", body, "-t", f"{length:.3f}",
                    *ENC_V, "-c:a", "aac", "-b:a", "192k", co], check=True)
    subprocess.run(["ffmpeg", "-y", "-hide_banner", "-loglevel", "error", "-i", co, "-i", body, "-filter_complex",
                    "[1:v]fade=t=in:st=0:d=0.15:color=white[b];[0:v][0:a][b][1:a]concat=n=2:v=1:a=1[v][a]",
                    "-map", "[v]", "-map", "[a]", *ENC_V[:5], "20", *ENC_V[6:], "-c:a", "aac", "-b:a", "192k",
                    "-movflags", "+faststart", out], check=True)
    os.remove(co)
    return {"from": round(a, 2), "seconds": length}


def hook_check(path):
    """itzjk/hookcheck verdict on the first 1.5 s; never blocks the episode."""
    try:
        r = subprocess.run(["hookcheck", path, "--json"], capture_output=True, text=True, timeout=300)
        d = json.loads(r.stdout)
        m = d.get("measurements", {})
        return {"risk": d.get("risk"), "reasons": d.get("reasons", [])[:3], "motion": m.get("opening_motion"),
                "sound_at": m.get("audio_onset_s"), "candidate": m.get("candidate_start_s")}
    except Exception as e:  # noqa: BLE001 - the check is advice, the episode still gets published
        return {"risk": None, "error": str(e)[:120]}


def hook_first(story, segments, fx, total, body, out, cold=True):
    """Build the final short: with the punch-first opening when cold is True (the "result" opening), else as rendered.
    Returns (cold_open, hookcheck)."""
    co = None
    try:
        if not cold:
            raise LookupError("opening type without cold open")
        t = hook_time(story, segments, fx)
        co = add_cold_open(body, t, total, out)
    except Exception as e:  # noqa: BLE001 - no cold open wanted or no punch time: the episode as rendered
        log("cold open:", str(e)[:120])
        shutil.copyfile(body, out)
    hc = hook_check(out)
    if hc.get("risk") == "high":
        cand = hook_check(body).get("candidate")
        if cand is not None:
            alt = out + ".alt.mp4"
            co2 = add_cold_open(body, cand, total, alt, start=max(0.0, cand - 0.3))
            hc2 = hook_check(alt)
            if RISK_ORDER.get(hc2.get("risk"), 3) < RISK_ORDER["high"]:
                co2["repair"] = True
                os.replace(alt, out)
                co, hc = co2, hc2
            else:
                os.remove(alt)
    os.remove(body)
    log("hook check:", hc.get("risk"), "| opening from", (co or {}).get("from", 0), "s")
    return co, hc


# ---------------------------------------------------------------- render
def cover(img):
    h, w = img.shape[:2]
    s = max(W / w, H / h) * 1.14
    img = cv2.resize(img, (int(w * s + 0.5), int(h * s + 0.5)), interpolation=cv2.INTER_LANCZOS4)
    return img


PUSH_IN = (0.18, 0.7)  # first shot: extra zoom and the seconds it takes, so the opening second has clear motion


def kenburns_frames(img, n, mode, levels=None, flags=None, push=False):
    big = cover(img)
    bigs = [cover(cv2.imread(p)) for p in levels] if levels else None
    bh, bw = big.shape[:2]
    for f in range(n):
        p = f / max(n - 1, 1)
        p = p * p * (3 - 2 * p)
        z = 1.0 + 0.10 * (p if mode % 2 == 0 else 1 - p)
        if push:
            q = min(f / (PUSH_IN[1] * FPS), 1.0)
            z += PUSH_IN[0] * (1 - (1 - q) ** 3)
        dx = (bw - W) / 2 * 0.5 * (p - 0.5) * (1 if mode % 3 == 0 else -1) if mode % 4 else 0.0
        dy = (bh - H) / 2 * 0.35 * (0.5 - p)
        cx, cy = bw / 2 + dx, bh / 2 + dy
        m = np.array([[z, 0, W / 2 - z * cx], [0, z, H / 2 - z * cy]], dtype=np.float32)
        src = big
        if bigs is not None:
            o = float(flags[f]) if (flags is not None and f < len(flags)) else 0.0
            src = bigs[int(round(o * (len(bigs) - 1)))]
        yield cv2.warpAffine(src, m, (W, H), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)


def render(images, segments, total, ass_path, audio_path, out_path, mouths=None, fx=None):
    raw = out_path + ".video.mp4"
    cmd = ["ffmpeg", "-y", "-hide_banner", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "bgr24",
           "-s", f"{W}x{H}", "-r", str(FPS), "-i", "-", "-vf", "scale=out_color_matrix=bt709:out_range=tv",
           "-c:v", "libx264", "-preset", "veryfast", "-crf", "16", "-pix_fmt", "yuv420p",
           "-colorspace", "bt709", "-color_primaries", "bt709", "-color_trc", "bt709", "-color_range", "tv", raw]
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
        for k, fr in enumerate(kenburns_frames(img, n + (xf if has_next else 0), i, alt, fl, push=i == 0)):
            if k >= n:
                tail.append(fr)
                continue
            if k < len(prev_tail):
                a = (k + 1) / (len(prev_tail) + 1)
                fr = cv2.addWeighted(prev_tail[k], 1 - a, fr, a, 0)
            clean = fr
            if fx:
                dt = written / FPS - fx["t"]
                fr = overlay_emoji(punch_camera(fr, dt), fx["emoji"], dt)
            pr.stdin.write(fr.tobytes())
            written += 1
            last = clean
        prev_tail = tail
    while written < total_frames:
        pr.stdin.write(last.tobytes())
        written += 1
    pr.stdin.close()
    if pr.wait() != 0:
        raise RuntimeError("video encode failed")
    mixed = final_audio(audio_path, fx, total, out_path + ".audio.m4a")
    ass_arg = ass_path.replace("\\", "/").replace(":", "\\:")
    subprocess.run(["ffmpeg", "-y", "-hide_banner", "-loglevel", "error", "-i", raw, "-i", mixed,
                    "-vf", f"ass='{ass_arg}'", "-c:v", "libx264", "-preset", "veryfast", "-crf", "20",
                    "-pix_fmt", "yuv420p", "-colorspace", "bt709", "-color_primaries", "bt709", "-color_trc", "bt709",
                    "-color_range", "tv", "-c:a", "copy", "-shortest", "-movflags", "+faststart", out_path], check=True)
    os.remove(raw)
    os.remove(mixed)


def build_audio(segments, folder, total):
    """The one Gemini dialogue recording, delayed by the lead-in, padded to the video length and loudness-normalised."""
    path = os.path.join(folder, "voice.m4a")
    src, lead = segments[0]["audio"], segments[0]["off"]
    flt = (f"aresample=44100,adelay={int(lead * 1000)}|{int(lead * 1000)},apad,atrim=0:{total:.3f},"
           f"loudnorm=I=-15:TP=-1.5,afade=t=out:st={max(total - 0.4, 0):.3f}:d=0.4")
    subprocess.run(["ffmpeg", "-y", "-hide_banner", "-loglevel", "error", "-i", src, "-af", flt,
                    "-c:a", "aac", "-b:a", "160k", path], check=True)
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


META_PROMPT = """هذه حلقة قصيرة من قناة الأنيميشن السعودية «زوزو وكيكي» بعنوان: {title}
الفكرة: {topic}
الكلام:
{lines}
هذي عبارات يكتبها السعوديين فعلاً في بحث يوتيوب الحين (من اقتراحات البحث):
{keywords}
اكتب للنشر في يوتيوب:
1) description: نبذة من سطرين باللهجة السعودية البيضاء فقط، عربي بدون أي كلمة إنجليزية، تثير الفضول، بدون حرق السر أو النهاية، وتنتهي بسؤال يحمّس المشاهد يعلّق.
2) hashtags: من 3 إلى 5 وسوم عربية فقط، الأهم أولاً، كل وسم كلمة أو كلمتين بدون مسافات وتبدأ بـ #.
3) tags: من 8 إلى 15 كلمة بحث عربية تصف هذي الحلقة بالضبط، مع اختلافات الكتابة اللي الناس يكتبونها (مثل معلومة ومعلومات، أسطورة واسطورة، زوزو وكيكي وزوزو و كيكي).
استخدم من عبارات البحث فوق اللي توصف الحلقة فعلاً فقط. ممنوع أسماء أشخاص حقيقيين أو قنوات ثانية، وممنوع أي كلمة ما لها علاقة بالحلقة (هذا تضليل يعاقب عليه يوتيوب)، وممنوع كلمة «أطفال».
أعد JSON فقط بهذا الشكل: {{"description": "...", "hashtags": ["#...", "#..."], "tags": ["...", "..."]}}"""
BASE_TAGS = ["#زوزو_وكيكي", "#هل_تعلم", "#معلومات", "#كرتون_سعودي"]
STORY_TAGS = ["#زوزو_وكيكي", "#حكايات", "#كرتون_سعودي"]
MAKE_TAGS = ["#زوزو_وكيكي", "#كيف_يصنع", "#كرتون_سعودي"]
RIDDLE_TAGS = ["#زوزو_وكيكي", "#ألغاز", "#كرتون_سعودي"]
TRUEFALSE_TAGS = ["#زوزو_وكيكي", "#صح_ولا_غلط", "#كرتون_سعودي"]
GAME_TAGS = ["#زوزو_وكيكي", "#ألعاب", "#ترند"]
BASE_KEYWORDS = ["زوزو وكيكي", "زوزو و كيكي", "كرتون سعودي", "انيميشن سعودي", "هل تعلم", "معلومات غريبة"]
STORY_KEYWORDS = ["زوزو وكيكي", "زوزو و كيكي", "كرتون سعودي", "انيميشن سعودي", "حكايات"]
MAKE_KEYWORDS = ["زوزو وكيكي", "زوزو و كيكي", "كرتون سعودي", "كيف يصنع", "طريقة صنع"]
RIDDLE_KEYWORDS = ["زوزو وكيكي", "زوزو و كيكي", "كرتون سعودي", "ألغاز", "لغز"]
TRUEFALSE_KEYWORDS = ["زوزو وكيكي", "زوزو و كيكي", "كرتون سعودي", "صح ولا غلط", "صح ام خطأ"]
GAME_KEYWORDS = ["زوزو وكيكي", "زوزو و كيكي", "كرتون سعودي", "العاب", "لعبة ترند"]

# What Saudis type into YouTube search right now (public YouTube autocomplete, Saudi region, Arabic) — a few calls a run.
SUGGEST_SEEDS = {"story": ["قصص", "حكاية", "اساطير"], "make": ["كيف يصنع", "كيف تصنع"], "fact": ["هل تعلم", "معلومات غريبة"],
                 "riddle": ["الغاز", "لغز", "حزورة"], "truefalse": ["صح ام خطأ", "صح ولا غلط"], "game": ["العاب", "لعبة"],
                 "occasion": ["معلومات", "قصص"], "custom": ["هل تعلم", "معلومات"]}
# Words always fine in tags whatever the episode is about; every other tag word must appear in the episode itself.
GENERIC_TAG_WORDS = set("""كرتون انيميشن أنيميشن سعودي سعوديه سعودية زوزو كيكي وكيكي شورتس معلومات معلومه معلومة غريبه غريبة
تعلم هل قصص قصه قصة عائلي عائلية عائليه حكايه حكاية حكايات مغامره مغامرة مغامرات حقائق حقيقه حقيقة سر اسرار أسرار عجائب
مدهش مدهشه مدهشة اسطوره أسطورة اساطير أساطير خرافه خرافة خرافات يصنع تصنع صنع لغز ألغاز الغاز حزوره حزورة صح ولا غلط خطأ ام لعبة لعبه العاب ألعاب ترند""".split())


def yt_suggest(q):
    url = ("https://suggestqueries.google.com/complete/search?client=firefox&ds=yt&hl=ar&gl=SA&q="
           + urllib.parse.quote(q))
    data = json.loads(urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"}),
                                             timeout=20).read().decode("utf-8"))
    return [str(x) for x in (data[1] if len(data) > 1 else [])]


def keyword_ideas(kind, title):
    seeds = list(SUGGEST_SEEDS.get(kind, SUGGEST_SEEDS["custom"]))
    words = [w for w in norm_ar(title).split() if len(w) > 3][:2]
    seeds += words
    out = []
    for q in seeds:
        try:
            for x in yt_suggest(q):
                x = x.strip()
                if 3 <= len(x) <= 40 and x not in out and not unsafe(x) and not not_saudi(x) and not re.search(r"[A-Za-z]", x):
                    out.append(x)
        except Exception as e:  # noqa: BLE001 - suggestions only sharpen the wording; meta still works without them
            event("keywords", "youtube-suggest", False, e)
            break
    if out:
        event("keywords", "youtube-suggest", True, f"{len(out)} phrases")
    return out[:30]


def relevant(tag, episode_words):
    ws = [w for w in norm_ar(str(tag).replace("#", " ").replace("_", " ")).split() if len(w) > 2]
    return bool(ws) and all(w in episode_words or norm_ar(w) in GENERIC_NORM for w in ws)


GENERIC_NORM = {norm_ar(w) for w in GENERIC_TAG_WORDS}


def fit_tags(tags, limit=480):
    """YouTube counts 500 characters for all tags together, a tag with a space costs 2 more (it gets quoted)."""
    out, used = [], 0
    for t in tags:
        t = re.sub(r"\s+", " ", str(t).replace("#", " ").replace("_", " ")).strip()
        if len(t) < 2 or len(t) > 100 or t in out or re.search(r"[<>A-Za-z]", t):
            continue
        cost = len(t) + (2 if " " in t else 0) + (1 if out else 0)
        if used + cost > limit:
            break
        out.append(t)
        used += cost
    return out


def make_meta(story, topic, kind=""):
    lines = "\n".join(f"{NAME_AR[s['speaker']]}: {s['line']}" for s in story["shots"])
    kw = keyword_ideas(kind, story["title"])
    episode_words = set(norm_ar(" ".join([story["title"], topic or "", lines])).split())
    base_kw = {"story": STORY_KEYWORDS, "make": MAKE_KEYWORDS, "riddle": RIDDLE_KEYWORDS,
               "truefalse": TRUEFALSE_KEYWORDS, "game": GAME_KEYWORDS}.get(kind, BASE_KEYWORDS)
    base_tags = {"story": STORY_TAGS, "make": MAKE_TAGS, "riddle": RIDDLE_TAGS, "truefalse": TRUEFALSE_TAGS,
                 "game": GAME_TAGS}.get(kind, BASE_TAGS)
    for src, model in writers(light=True):
        if dead_writer(src, model):
            continue
        try:
            txt = write_text(src, model, META_PROMPT.format(
                title=story["title"], topic=topic, lines=lines, keywords="\n".join(f"- {k}" for k in kw) or "- (لا يوجد)"),
                temperature=0.6, max_tokens=800)
            m = re.search(r"\{.*\}", txt, flags=re.S)
            d = json.loads(m.group(0)) if m else {}
            desc = fix_names(str(d.get("description", "")).strip())
            desc = re.sub(r"\s*[—–-]?\s*[A-Za-z][A-Za-z0-9 ,'’!?.:;-]*", " ", desc)      # Arabic only: drop any English
            desc = re.sub(r"[ \t]{2,}", " ", desc).strip()
            tags = ["#" + re.sub(r"[#\s]+", "_", str(t)).strip("_") for t in (d.get("hashtags") or []) if str(t).strip()]
            tags = [t for t in tags if not re.search(r"[A-Za-z]", t) and relevant(t, episode_words)]
            if len(desc) < 20 or len(tags) < 2 or not_saudi(desc) or re.search(r"[<>]", desc):
                raise ValueError("meta too short")
            tags = list(dict.fromkeys(base_tags[:1] + tags))[:5]
            kws = [t for t in (d.get("tags") or []) if relevant(t, episode_words) and not unsafe(t) and not not_saudi(t)]
            kws = fit_tags(base_kw + kws)
            dropped = len(d.get("tags") or []) - (len(kws) - len(base_kw))
            event("meta", model, True, f"{len(kws)} tags, {dropped} off-topic dropped")
            return {"description": desc, "hashtags": tags, "tags": kws, "keywords_seen": kw[:15], "source": model}
        except Exception as e:  # noqa: BLE001
            event("meta", model, False, e)
            log("meta fail", model, str(e)[:160])
    event("meta", "template", True)
    return {"description": f"{story['title']} شوفوا السر مع زوزو وكيكي، وقولوا لنا في التعليقات وش أكثر شي دهشكم!",
            "hashtags": base_tags, "tags": fit_tags(base_kw), "keywords_seen": kw[:15], "source": "template"}


STAGES = ["story", "images", "voices", "mouths", "video", "meta"]


def _load_state(folder):
    p = os.path.join(folder, "state.json")
    return json.load(open(p, encoding="utf-8")) if os.path.exists(p) else {}


def _save_state(folder, st):
    st.setdefault("events", []).extend(EVENTS)
    usage = st.setdefault("usage", {})
    for k, v in USAGE.items():
        usage[k] = usage.get(k, 0) + v
    EVENTS.clear()
    USAGE.clear()
    json.dump(st, open(os.path.join(folder, "state.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)


def run_stage(stage, folder):
    os.makedirs(folder, exist_ok=True)
    st = _load_state(folder)
    t0 = time.time()
    log("stage", stage)
    try:
        if stage == "story":
            CHAT_MODELS[:] = heal_models()            # ModelScope chat models: only for the search-trend hooks
        if stage == "story":
            cal = saudi_calendar()
            slot = os.environ.get("SLOT", "manual")
            rnd = random.Random(f"{cal['date']}-{slot}")
            try:
                hist = episode_history()
                event("history", "github", True, f"{len(hist)} episodes")
            except Exception as e:  # noqa: BLE001 - no history only weakens the repeat check, the episode still gets made
                hist = []
                event("history", "github", False, e)
            try:
                refresh_formulas()
            except Exception as e:  # noqa: BLE001 - the episode is made with whatever formulas exist
                event("viral", "engine", False, e)
            try:
                refresh_games()
            except Exception as e:  # noqa: BLE001 - without a trend list the episode is a regular one
                event("games", "engine", False, e)
            hook = pick_hook(rnd)
            kind = pick_kind(cal, rnd, [h.get("kind", "") for h in hist[:2]])
            if kind != "custom" and game_due(hist):
                kind = "game"                   # a new kid-safe game trend gets its episode now, at most one a day
            if kind in ("riddle", "truefalse"):
                hook = "challenge"              # a riddle or a true-or-false opens on its question, never on its answer
            elif kind == "game" and hook == "result":
                hook = "question"
            elif kind == "story" and hook == "life":
                hook = "shock"                  # a tale opens inside its own world, not in the viewer's day
            seed = ground_fact(None if kind == "custom" else pick_seed(kind, hist, rnd, month=int(cal["date"][5:7])))
            formula = pick_formula(kind, rnd)
            idea = make_idea(cal, kind, hist, seed, formula)
            plan = {"kind": kind, "idea": idea["idea"], "audience": idea["audience"], "calendar": calendar_line(cal),
                    "hook": hook, "seed_note": (seed or {}).get("note", ""), "reference": (seed or {}).get("reference", ""),
                    "formula": (formula or {}).get("text", ""), "heritage": (seed or {}).get("heritage", "")}
            log("plan:", json.dumps({k: (v[:300] if isinstance(v, str) else v) for k, v in plan.items()}, ensure_ascii=False))
            story = make_story(plan)
            if kind == "game":
                story = game_scrub(story, (seed or {}).get("names", []))
            json.dump(story, open(os.path.join(folder, "story.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)
            st.update({"topic": idea["idea"], "kind": kind, "audience": idea["audience"], "similar": idea["similar"], "trends_used": idea.get("trends", 0),
                       "search_trends": idea.get("search", []), "occasion": cal["today"], "calendar": plan["calendar"], "history_count": len(hist),
                       "slot": slot, "title": story["title"], "created": now_iso(), "hook": hook, "seed": (seed or {}).get("key", ""),
                       "subject": (seed or {}).get("title", ""), "formula": (formula or {}).get("label", ""),
                       "hook_options": story.get("hooks", []), "hook_pick": story.get("hook_pick"),
                       "factcheck": story.get("factcheck"),
                       "sources": {"idea": idea["source"], "story": story.get("source", "")}})
        else:
            story = json.load(open(os.path.join(folder, "story.json"), encoding="utf-8"))
            shots = story["shots"]
            if stage == "images":
                st["images"], st["sources"]["images"] = make_images(shots, folder, story["setting"], story.get("outfits"))
            elif stage == "voices":
                segs, total, audio, src = make_voices(shots, folder)
                st.update({"segments": segs, "total": total, "audio": audio})
                st["sources"]["voices"] = src
            elif stage == "mouths":
                st["mouths"] = make_mouths(shots, st["images"], folder)
                st["sources"]["mouths"] = f"liveportrait {sum(1 for m in st['mouths'] if m)}/{len(shots)}"
            elif stage == "video":
                json.dump({"segments": st["segments"], "total": st["total"], "images": st["images"],
                           "title": story["title"], "mouths": st["mouths"]},
                          open(os.path.join(folder, "segments.json"), "w", encoding="utf-8"), ensure_ascii=False)
                ass = os.path.join(folder, "captions.ass")
                build_ass(st["segments"], story["title"], ass)
                fx = punch_fx(story, st["segments"])
                st["fx"] = {k: (os.path.basename(v) if k in ("emoji", "sfx", "pop") else v) for k, v in (fx or {}).items()}
                body = os.path.join(folder, "body.mp4")
                render(st["images"], st["segments"], st["total"], ass, st["audio"], body, st["mouths"], fx)
                st["cold_open"], st["hookcheck"] = hook_first(story, st["segments"], fx, st["total"], body,
                                                              os.path.join(folder, "short.mp4"),
                                                              cold=st.get("hook", "result") == "result")
                event("hook", "hookcheck", st["hookcheck"].get("risk") is not None, st["hookcheck"].get("risk"))
                cv2.imwrite(os.path.join(folder, "cover.jpg"), cv2.resize(cv2.imread(st["images"][0]), (360, 640),
                            interpolation=cv2.INTER_AREA), [cv2.IMWRITE_JPEG_QUALITY, 85])
                st["seconds"] = round(duration(os.path.join(folder, "short.mp4")), 1)
                event("video", "ffmpeg", True, f"{st['seconds']:.1f}s")
            elif stage == "meta":
                meta = make_meta(story, st.get("topic", ""), st.get("kind", ""))
                st["meta"] = meta
                st["sources"]["meta"] = meta["source"]
                write_report(folder, story, st)
            else:
                raise SystemExit(f"unknown stage {stage}")
    except Exception as e:
        event(stage, "engine", False, e)
        st.setdefault("timing", {})[stage] = round(time.time() - t0, 1)
        st["failed_stage"] = stage
        _save_state(folder, st)
        raise
    st.setdefault("timing", {})[stage] = round(time.time() - t0, 1)
    _save_state(folder, st)
    log("stage done", stage, f"{time.time() - t0:.0f}s")


def write_report(folder, story, st):
    meta = st["meta"]
    report = {
        "title": story["title"], "topic": st.get("topic"), "kind": st.get("kind"), "audience": st.get("audience"),
        "occasion": st.get("occasion", []), "calendar": st.get("calendar", ""), "similar": st.get("similar"),
        "outfits": story.get("outfits", DEFAULT_OUTFITS),
        "history_count": st.get("history_count"), "trends_used": st.get("trends_used", 0), "search_trends": st.get("search_trends", []), "fx": st.get("fx"), "slot": st.get("slot"), "created": st.get("created"),
        "seconds": st.get("seconds") or round(st["total"], 1), "shots": len(story["shots"]),
        "hook": st.get("hook"), "seed": st.get("seed"), "subject": st.get("subject", ""), "formula": st.get("formula", ""),
        "hook_options": st.get("hook_options", []), "hook_pick": st.get("hook_pick"),
        "cold_open": st.get("cold_open"), "hookcheck": st.get("hookcheck"),
        "talking_mouths": sum(1 for m in st["mouths"][:len(story["shots"])] if m), "sources": st["sources"],
        "factcheck": st.get("factcheck"),
        "description": meta["description"], "hashtags": meta["hashtags"], "tags": meta.get("tags", []),
        "keywords_seen": meta.get("keywords_seen", []),
        "lines": [{"speaker": s["speaker"], "line": s["line"]} for s in story["shots"]],
        "timing": st.get("timing", {}), "usage": st.get("usage", {}), "events": st.get("events", []) + EVENTS,
    }
    for k, v in USAGE.items():
        report["usage"][k] = report["usage"].get(k, 0) + v
    json.dump(report, open(os.path.join(folder, "report.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    with open(os.path.join(folder, "notes.md"), "w", encoding="utf-8") as f:
        f.write(f"{meta['description']}\n\n{' '.join(meta['hashtags'])}\n\n")
        f.write("<!--zk " + json.dumps({"kind": st.get("kind"), "idea": st.get("topic"), "aud": st.get("audience"),
                                        "hook": st.get("hook"), "seed": st.get("seed", "")},
                                       ensure_ascii=False).replace("--", "- -") + "-->\n")
    with open(os.path.join(folder, "title.txt"), "w", encoding="utf-8") as f:
        f.write(story["title"])
    log("DONE", json.dumps({k: report[k] for k in ("title", "seconds", "talking_mouths", "sources")}, ensure_ascii=False))


def main():
    if len(sys.argv) == 3 and sys.argv[1] == "--rerender":
        return rerender(os.path.abspath(sys.argv[2]))
    if len(sys.argv) == 3 and sys.argv[1] == "--log":
        return log_history(os.path.abspath(sys.argv[2]))
    if not TOK:
        sys.exit("MS_TOKEN missing")
    if len(sys.argv) == 3 and sys.argv[1] == "--stage":
        return run_stage(sys.argv[2], os.path.abspath(os.environ.get("EP_DIR") or os.path.join(OUT, "ep")))
    folder = os.environ.get("EP_DIR") or os.path.join(OUT, datetime.datetime.now(RIYADH).strftime("%Y-%m-%d_%H%M"))
    for stage in STAGES:
        run_stage(stage, os.path.abspath(folder))


if __name__ == "__main__":
    main()
