#!/usr/bin/env python3
"""Build the five episode libraries (world tales, legends, Arabic/Eastern tales, "how is it made" things, subjects for
amazing-fact episodes) from free, public-domain sources, filter them for a family audience, and write them as
compressed JSON lines:

    library/world.jsonl.gz   library/legend.jsonl.gz   library/arab.jsonl.gz   library/make.jsonl.gz
    library/fact.jsonl.gz    library/myth.jsonl.gz   library/heritage.jsonl.gz

Each line: {"i": stable id, "t": title, "s": source, "x": text}. The id is the pool's first letter + the first 9 hex
characters of sha1(title + "|" + first 300 characters of text), so rebuilding or adding entries never changes old ids.

Usage:  pip install pandas pyarrow   (git must be installed)
        python build_library.py --cache cache --out library
Everything downloaded is kept in --cache, so a second run is offline and gives the same files.
"""
import argparse
import collections
import gzip
import hashlib
import html
import json
import os
import re
import subprocess
import time
import urllib.parse
import urllib.request

import pandas as pd

UA = {"User-Agent": "Mozilla/5.0 (story-library builder)"}
CACHE = "cache"


def log(*a):
    print(*a, flush=True)


# ------------------------------------------------------------------ downloads (cached)
def fetch(url, path, pause=0.0, tries=4):
    """Download url to path once; retries on 429/5xx with a growing wait."""
    if os.path.exists(path) and os.path.getsize(path) > 0:
        return path
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    for k in range(tries):
        try:
            data = urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=120).read()
            with open(path + ".part", "wb") as f:
                f.write(data)
            os.replace(path + ".part", path)
            time.sleep(pause)
            return path
        except Exception as e:  # noqa: BLE001 - retried, then reported
            log("  retry", k + 1, url[:90], str(e)[:80])
            time.sleep(20 * (k + 1))
    raise RuntimeError(f"download failed: {url}")


def hf_parquet(dataset):
    """All parquet files of a Hugging Face dataset (any config, any split) as one DataFrame."""
    meta = json.loads(urllib.request.urlopen(urllib.request.Request(
        f"https://huggingface.co/api/datasets/{dataset}/parquet", headers=UA), timeout=60).read().decode())
    frames = []
    for cfg, splits in meta.items():
        for split, urls in splits.items():
            for n, u in enumerate(urls):
                p = fetch(u, f"{CACHE}/hf/{dataset.replace('/', '__')}/{cfg}-{split}-{n}.parquet")
                frames.append(pd.read_parquet(p))
    return pd.concat(frames, ignore_index=True)


def gutenberg(book_id):
    return fetch(f"https://www.gutenberg.org/cache/epub/{book_id}/pg{book_id}-images.html", f"{CACHE}/gutenberg/{book_id}.html", 1)


def wikipedia(title):
    """Raw wikitext through index.php?action=raw (the API endpoint answers 429 to shared IPs; this one does not)."""
    t = urllib.parse.quote(title.replace(" ", "_"))
    return open(fetch(f"https://en.wikipedia.org/w/index.php?title={t}&action=raw",
                      f"{CACHE}/wikipedia/{title.replace('/', '_')}.txt", 6), encoding="utf-8").read()


def openiti(repo, path):
    """One text from an OpenITI century repository (classical Arabic, public domain), fetched with a sparse clone."""
    d = f"{CACHE}/openiti/{repo}"
    if not os.path.isdir(d):
        subprocess.run(["git", "clone", "-q", "--filter=blob:none", "--no-checkout", "--depth", "1",
                        f"https://github.com/OpenITI/{repo}", d], check=True)
    if not os.path.exists(f"{d}/{path}"):
        subprocess.run(["git", "-C", d, "checkout", "-q", "HEAD", "--", path], check=True)
    return f"{d}/{path}"


# ------------------------------------------------------------------ filters (English, German, Arabic)
RELIG_EN = re.compile(
    r"\b(god|gods|goddess|goddesses|devil|devils|satan|hell|heaven|heavenly|christ|jesus|christian|church|churches|chapel|"
    r"priest|priests|parson|bishop|monk|monks|nun|nuns|saint|pope|bible|holy|prayer|prayers|pray|prayed|angel|angels|demon|"
    r"demons|sinner|crucifix|easter|christmas|baptism|baptized|paradise|purgatory|allah|mosque|idol|brahman|brahmin|buddha|"
    r"jupiter|zeus|mercury|venus|apollo|hercules|minerva|juno|odin|thor|loki)\b", re.I)
VIOL_EN = re.compile(
    r"\b(kill|kills|killed|killing|murder|murdered|murderer|slay|slays|slew|slain|blood|bloody|behead|beheaded|head off|hang|"
    r"hanged|hanging|gallows|cannibal|devour|devoured|corpse|corpses|dead body|skull|bones|cut off|chopped|burnt|burned to death|"
    r"drown|drowned|poison|poisoned|wine|beer|ale|brandy|drunk|drunken|whisky|pig|pigs|swine|pork|bacon|sausage|ham|naked|bosom|"
    r"witch|witches|ghost|ghosts|grave|graves|coffin|executed|execution|torture|tortured|stab|stabbed|sword|axe|knife|gun|shot)\b",
    re.I)
GODS = re.compile(
    r"\b(zeus|hera|athena|apollo|artemis|ares|aphrodite|hermes|hephaestus|poseidon|hades|demeter|dionysus|persephone|odin|thor|"
    r"freyja|freya|freyr|frey|loki|baldr|balder|tyr|heimdall|frigg|njord|ra|osiris|isis|horus|anubis|thoth|vishnu|shiva|brahma|"
    r"indra|krishna|rama|ganesha?|durga|kali|lakshmi|hanuman|garuda|amaterasu|susanoo|izanagi|izanami|quetzalcoatl|"
    r"huitzilopochtli|tezcatlipoca|marduk|ishtar|inanna|enki|enlil|baal|jupiter|juno|neptune|pluto|vulcan|minerva|diana|bacchus|"
    r"lugh|dagda|morrigan|brigid|perun|veles|svarog|ukko|jade emperor|guanyin|bodhisattva|buddh\w*|arjuna|ravana|sita|parvati|"
    r"surya|agni|varuna|yama|titans?|olympian|valkyries?|asgard|mahabharata|ramayana|vedas?|vedic|purana|torah|gospel|apostle|"
    r"moses|solomon|sulayman|david|noah|jesus|mary|muhammad|prophet|messiah|church|temple of|holy|sacred|ritual|worship\w*)\b",
    re.I)
DARK_EN = re.compile(r"\b(sacrific\w*|shrine|idol|lover|lovers|adulter\w*|mistress|ghost\w*|haunt\w*|spectre|specter|devil\w*|"
                     r"demon\w*|skeleton\w*)\b", re.I)
LEGEND_BAD = re.compile(
    r"\b(goddess\w*|demoness\w*|christianity|easter|sun god|vampir\w*|ghoul\w*|witch\w*|hag|hags|skull\w*|head\w* sever|sever\w*|"
    r"grotesque|demon|demons|demonic|devil\w*|god|gods|deity|deities|divine|soul|souls|dead|death|undead|ghost\w*|corpse|"
    r"zombie\w*|cannibal\w*|hell|angel\w*|jinn\w*|jinni|djinn|evil|malevolent|blood\w*|melt\w*|kill\w*|"
    r"eats? (?:humans|people|children|men)|child-eating|man-eating|devour|succubus\w*|incubus\w*|seduc\w*|naked|sexual|lust|"
    r"biblical|bible|christian|islamic|quran|qur'an|jewish|hindu|buddhist|christ|saint|relic|church|prophet|torture\w*|"
    r"disease\w*|plague\w*|suicide|murder\w*|sacrific\w*|weapon\w*|sword\w*|spear|axe|arrow|bow|dagger\w*|armor|armour|shield|"
    r"gun|bomb|poison\w*|severed)\b", re.I)
MAKE_BAD = re.compile(
    r"\b(cannon\w*|guns?|rifles?|pistols?|missiles?|grenades?|bombs?|bullets?|torpedo\w*|warship\w*|military|army|revolver|"
    r"shotgun|ammunition|cartridges|tanks?|swords?|knife|knives|daggers?|axes?|machete|blades?|bows?|arrows?|crossbows?|archery|"
    r"spear|orthos\w*|prosthe\w*|skin culture|surgical|syringes?|catheter\w*|hearing aids?|wheelchairs?|decorative|beer|wine|"
    r"whiske?y|vodka|rum|gin|liquor|spirits|brandy|tequila|sake|cider|champagne|cognac|bourbon|lager|ale|liqueur|cigars?|"
    r"cigarettes?|tobacco|pipes?|vape|lighters?|matches|fireworks?|flares?|explosives?|dynamite|bacon|hams?|pork|sausages?|"
    r"hot dogs?|pepperoni|salami|prosciutto|lard|gelatin|pigs?|pills?|tablets?|vaccines?|medicines?|drugs?|pharmaceutical|"
    r"insulin|coffins?|caskets?|urns?|taxidermy|furs?|slaughter|abattoir|meat processing|electric|electrical|electricity|"
    r"battery|batteries|lithium|generator|transformer|power|casino|slot machines?|playing cards|dice|roulette|lottery|tattoos?|"
    r"lingerie|bras?|condoms?|church|bells?|crucifix|rosary|bible|organ|religious|icons?|nail polish|lipstick|cosmetics|"
    r"perfume bottles|wigs?|chainsaws?|torch|welding|furnace|flamethrower|matzah|matzo|communion|hot cross|easter|christmas|"
    r"hanukkah|passover|lent|halloween|communist|kosher|prosphora|ramadan|eid|diwali|monk|nun|pope|bishop|saint|angel|devil|"
    r"god|blood|barbie|lego|pok[eé]mon|disney|marvel|nintendo|hasbro|mattel|evel knievel)\b", re.I)
DE_BAD = re.compile(r"Geliebte|Liebhaber|Ehebruch|buhl|nackt|Wein|betrunken|trunken|Rausch|Schwein|Gott|Allah|Moschee|Gebet|bete|"
                    r"betete|Prophet|Koran|Predigt|Kanzel|Imam|Teufel|Hölle|Paradies|Tod|tot |toten|sterb|starb|Leiche|Grab|töte|"
                    r"getötet|Blut|Hure|Furz|furz|scheiß|Scheiß|piss|Arsch|obszön|bartlos|Knabe|Beischlaf|schlief mit|Henker|"
                    r"hängen|gehängt|Kopf ab|Muselm|Christ|Kirche|Pfarrer|Mönch|Dieb|stehlen|gestohlen", re.I)
EN_JUHA_BAD = re.compile(r"\b(god|allah|prophet|mosque|pulpit|pray|prayer|preach|congregation|mussulm\w*|believers|koran|heaven|"
                         r"hell|paradise|devil|wine|drunk|dead|death|die|died|grave|corpse|kill|killed|blood|naked|lover)\b", re.I)
DIAC = re.compile(r"[\u064B-\u0652\u0640]")
RELIG_AR = re.compile(
    r"النبي|رسول الله|صلى الله عليه|عليه السلام|عليهم السلام|رضي الله|رضى الله|القرآن|قرآن|آية|سورة|الصلاة|صلاة|يصلي|صلى ب|"
    r"المسجد|مسجد|الجنة|جهنم|النار|الوضوء|الأذان|الكعبة|الحج|صحابي|الصحابة|نبي|الأنبياء|ملك الموت|القيامة|الآخرة|الشيطان|"
    r"إبليس|فقه|الفقه|فتوى|أفتى|الإمام|الصوم|صام|الزكاة|اليهود|يهودي|النصارى|نصراني|الكفر|كافر|المشرك|شرك|بدعة|تعالى|سبحان|"
    r"الرب|ربه|ربك|ربي|التفسير|تفسير|المصحف|مصحف|المنبر|منبر|خطبة|الخطيب|المؤذن|يؤذن|الفقيه|الفقهاء|قرأ عليه|يقرأ القرآن|"
    r"القراءة في|ويعوق|الشريعة|السنة النبوية")
UNSAFE_AR = re.compile(
    r"الخمر|خمر|النبيذ|نبيذ|سكران|سكر من|زنا|زنى|عورة|نكاح|جماع|يجامع|عشق|معشوق|الغلمان|جارية|جواري|قينة|قتل|يقتل|فقتل|مقتول|"
    r"ذبح|(?<!\w)دم(?!\w)|دماء|سيف|السيف|رمح|ضرب عنق|الجلد|صلب|عذب|قبر|مقابر|الحرب|(?<!\w)حرب|غزا|غزو|الخنزير|خنزير|بول|"
    r"غائط|ضراط|ضرط|فساء|اللواط|لوطي|مخنث|سحر|ساحر|الجن(?!\w)|جني|عفريت|"
    r"(?<!\w)(?:برز|بارز|مبارزة|غزوة|غزوات|الغزاة|الجيش|جيش|جيوش|العسكر|القتال|وقتال|يقاتل|قاتلوا|المعركة|معركة|الأسرى|أسير|"
    r"الغنائم|غنائم|الغنيمة|المشركين|المشركون|الخوارج|الفتنة|الردة)(?!\w)")


# ------------------------------------------------------------------ text helpers
def html_text(fragment):
    t = re.sub(r"<(script|style)[^>]*>.*?</\1>", " ", fragment, flags=re.S)
    t = re.sub(r"<br\s*/?>|</p>|</div>|</h\d>", "\n", t)
    t = html.unescape(re.sub(r"<[^>]+>", " ", t))
    t = re.sub(r"[ \t\r\f\v]+", " ", t)
    t = re.sub(r"\[\d+\]", "", t)
    return re.sub(r"\n\s*\n+", "\n", t).strip()


def wiki_clean(w):
    w = re.sub(r"<ref[^>]*/>|<ref[^>]*>.*?</ref>", "", w, flags=re.S)
    w = re.sub(r"\{\{[^{}]*\}\}", "", w)
    w = re.sub(r"\[\[(?:[^|\]]*\|)?([^\]]+)\]\]", r"\1", w)
    w = re.sub(r"'''?|''", "", w)
    w = re.sub(r"\[https?://\S+ ([^\]]+)\]", r"\1", w)
    w = w.replace("[[", "").replace("]]", "")
    return re.sub(r"\s+", " ", w).strip(" .;,")


SKIP_TITLE = re.compile(r"^(contents|preface|introduction|notes?|index|illustrations?|list of|a list|life of|chapter|the project|by |"
                        r"edited|translated|to |dedicat|full-page|footnotes|appendix|glossary|aesop|the .* fairy book|"
                        r"japanese fairy tales|notes and references|transcriber|finis|the end|moral|application)", re.I)
FABLES = {"Aesop", "Phaedrus", "La Fontaine", "Fables"}


def split_book(book_id, src, level):
    """Cut a Gutenberg HTML book into tales at its <h2> or <h3> headings."""
    s = open(gutenberg(book_id), encoding="utf-8", errors="ignore").read()
    a, b = s.find("*** START OF"), s.find("*** END OF")
    s = s[a if a > 0 else 0: b if b > 0 else len(s)]
    parts = re.split(rf"(<{level}[^>]*>.*?</{level}>)", s, flags=re.S)
    out = []
    for i in range(1, len(parts) - 1, 2):
        title = re.sub(r"^\d+\s+", "", html_text(parts[i]).replace("\n", " ").strip(" .:")).strip()
        body = html_text(parts[i + 1])
        if not title or SKIP_TITLE.search(title) or re.fullmatch(r"[IVXLC]+\.?", title):
            continue
        if not (120 if src in FABLES else 250) <= len(body) <= 60000:
            continue
        out.append({"title": title.title() if title.isupper() else title, "src": src, "text": body})
    return out


# ------------------------------------------------------------------ 1. world tales
GUTENBERG_WORLD = {  # id: (source name, heading level or None = try h2/h3/h4 and keep the best)
    21: ("Aesop", "h2"), 11339: ("Aesop", "h2"), 19994: ("Aesop", "h2"), 5314: ("Grimm", "h3"),
    503: ("Lang Blue", "h2"), 540: ("Lang Red", "h2"), 641: ("Lang Violet", "h2"), 3282: ("Lang Brown", "h2"),
    5615: ("Lang Pink", "h2"), 2435: ("Lang Crimson", "h2"), 6746: ("Lang Grey", "h2"), 7277: ("Lang Green", "h2"),
    3027: ("Lang Orange", "h2"), 640: ("Lang Yellow", None), 27826: ("Lang Olive", None), 3454: ("Lang Lilac", None),
    7439: ("English (Jacobs)", "h2"), 14241: ("English (Jacobs)", "h2"), 7128: ("Indian (Jacobs)", "h2"),
    7885: ("Celtic (Jacobs)", "h2"), 34453: ("Celtic (Jacobs)", "h2"), 26019: ("Europa (Jacobs)", None),
    4018: ("Japanese", "h2"), 7871: ("Dutch", "h2"), 12814: ("Philippine", "h3"), 8933: ("Norse", "h2"),
    22373: ("Russian", None), 29021: ("Perrault", None), 37002: ("South India", None), 8299: ("Filipino", None),
    24714: ("Brazil", None), 32375: ("Shan", None), 3833: ("Australia", None), 38339: ("South Africa", None),
    55539: ("Korea", None), 58900: ("West Africa", None), 79327: ("French", None), 25512: ("Phaedrus", None),
    50316: ("La Fontaine", None), 13815: ("Fables", None), 62514: ("Jataka", None), 7518: ("Jataka", None),
    36039: ("Jataka", None), 45321: ("Serbia", None),
}
GUTENBERG_LEGEND_BOOKS = {47408: "English legends", 27499: "German legends", 6622: "Legends", 56597: "Hawaii legends"}


def world_and_legend_books():
    raw = []
    for bid, (src, lvl) in list(GUTENBERG_WORLD.items()) + [(b, (s, None)) for b, s in GUTENBERG_LEGEND_BOOKS.items()]:
        got = split_book(bid, src, lvl) if lvl else max((split_book(bid, src, h) for h in ("h2", "h3", "h4")), key=len)
        log(f"  gutenberg {bid} {src}: {len(got)}")
        raw += got
    for r in hf_parquet("jstonge1/folktales").itertuples():  # D. L. Ashliman's folktexts, 1,518 tales
        prov = r.provenance if isinstance(r.provenance, str) else ""
        raw.append({"title": str(r.tale_title).strip(), "src": f"{prov} (Ashliman)" if prov else "Ashliman", "text": str(r.text).strip()})
    for r in hf_parquet("monurcan/andersen_fairy_tales").itertuples():
        t = str(r.story).strip()
        title, body = (t.split("\n", 1) + [""])[:2]
        raw.append({"title": title.title() if title.isupper() else title.strip(), "src": "Andersen", "text": body.strip() or t})
    out, seen, why = [], set(), collections.Counter()
    for t in raw:
        title = re.sub(r"\s+", " ", t["title"]).strip()
        key = re.sub(r"[^a-z]", "", title.lower().replace("the ", ""))
        body = t["text"]
        if len(key) < 3:
            why["no title"] += 1; continue
        if key in seen:
            why["duplicate"] += 1; continue
        both = title + " " + body
        r, v, words = len(RELIG_EN.findall(both)), len(VIOL_EN.findall(both)), max(1, len(body.split()))
        if (RELIG_EN.search(title) or GODS.search(title) or r > 2 or GODS.search(body[:400]) or RELIG_EN.search(body[:400])
                or DARK_EN.search(both) or len(GODS.findall(body)) > 1
                or re.search(r"publisher|note|preface|introduction|contents", title, re.I)):
            why["religious/dark"] += 1; continue
        if (VIOL_EN.search(title) or re.search(r"\b(death|dead|die|dies|burial|funeral|bury|buried)\b", title, re.I)
                or v / words > 0.004 or v > 6):
            why["violent/unsuitable"] += 1; continue
        seen.add(key)
        out.append({"title": title, "src": t["src"], "text": body[:9000]})
    log(f"  world+legend books: {len(raw)} -> {len(out)} {dict(why)}")
    legend_books = [x for x in out if re.search(r"legends", x["src"], re.I)]
    world = [x for x in out if not re.search(r"legends", x["src"], re.I)]
    return world, legend_books


# ------------------------------------------------------------------ 2. legends
def legends():
    out, seen, why = [], set(), collections.Counter()

    def add(name, origin, desc, kind):
        key = re.sub(r"[^a-z]", "", name.lower())
        if not name or len(key) < 2:
            return
        if key in seen:
            why["duplicate"] += 1; return
        if LEGEND_BAD.search(name + " " + desc + " " + origin) or GODS.search(name + " " + desc):
            why["filtered"] += 1; return
        if len(desc) < 8:
            why["no description"] += 1; return
        seen.add(key)
        out.append({"title": name, "src": kind + (f" ({origin})" if origin else ""), "text": desc[:600]})

    for c in "ABCDEFGHIJKLMNOPQRSTUVWXYZ":
        for line in wikipedia(f"List of legendary creatures ({c})").splitlines():
            if re.match(r"^[#*]\s*\[\[", line):
                m = re.match(r"^[#*]\s*(.*?)\s*\((.*?)\)\s*[–—-]\s*(.*)$", line.strip())
                if m:
                    add(wiki_clean(m.group(1)), wiki_clean(m.group(2)), wiki_clean(m.group(3)), "Legendary creature")
    for line in wikipedia("List of mythological objects").splitlines():
        m = re.match(r"^\*\s*'''(.*?)'''\s*,?\s*(.*)$", line.strip())
        if not m:
            continue
        desc, origin = wiki_clean(m.group(2)), ""
        o = re.search(r"\(([^()]*(?:mythology|legend|folklore|epic)[^()]*)\)\s*$", desc, re.I)
        if o:
            origin, desc = o.group(1), desc[:o.start()].strip(" .,")
        add(wiki_clean(m.group(1)), origin, desc, "Mythical object")
    log(f"  legends: {len(out)} {dict(why)}")
    return out


# ------------------------------------------------------------------ 3. Arabic and Eastern tales
OPENITI_BOOKS = {
    "أخبار الأذكياء لابن الجوزي": ("0600AH", "data/0597IbnJawzi/0597IbnJawzi.Adhkiya/0597IbnJawzi.Adhkiya.Shamela0006938-ara1"),
    "أخبار الحمقى والمغفلين لابن الجوزي": ("0600AH", "data/0597IbnJawzi/0597IbnJawzi.AkhbarHamqaWaMughaffalin/"
                                            "0597IbnJawzi.AkhbarHamqaWaMughaffalin.Shamela0011068-ara1"),
    "البخلاء للجاحظ": ("0275AH", "data/0255Jahiz/0255Jahiz.Bukhala/0255Jahiz.Bukhala.Shamela0010501-ara1.mARkdown"),
    "كليلة ودمنة": ("0150AH", "data/0139IbnMuqaffac/0139IbnMuqaffac.KalilaWaDimna/0139IbnMuqaffac.KalilaWaDimna.Shamela0026537-ara1"),
    "الفرج بعد الشدة للتنوخي": ("0400AH", "data/0384MuhassinTanukhi/0384MuhassinTanukhi.FarajBacdaShidda/"
                                         "0384MuhassinTanukhi.FarajBacdaShidda.Shamela0012828-ara1.completed"),
}
STARTS_AR = re.compile(r"^(و?(أخبرنا|حدثنا|حدثني|أخبرني|أنبأنا|قال|حكى|حكي|بلغنا|بلغني|ذكر|روي|روى|عن|كان|وكان|دخل|جاء|مر|وقف|"
                       r"سأل|قيل|أتى|نظر|زعموا))")


def openiti_paragraphs(path):
    """OpenITI mARkdown: '# ' opens a paragraph, '~~' continues it, '### ' is a chapter heading, PageV..P.. are page marks."""
    cur = []
    for line in open(path, encoding="utf-8"):
        line = re.sub(r"PageV\d+P\d+", "", line.rstrip("\n"))
        if line.startswith("#META") or line.startswith("######"):
            continue
        if line.startswith("### "):
            if cur:
                yield " ".join(cur)
            cur = []
        elif line.startswith("# "):
            if cur:
                yield " ".join(cur)
            cur = [line[2:].strip()]
        elif line.startswith("~~"):
            cur.append(line[2:].strip())
    if cur:
        yield " ".join(cur)


def openiti_anecdotes(path):
    """A paragraph that opens like a report starts a new anecdote; long runs are cut at such openings inside them."""
    out, cur = [], ""
    for p in openiti_paragraphs(path):
        p = re.sub(r"\s+", " ", p).strip()
        if not p or re.fullmatch(r"[\W\d]+", p):
            continue
        if (STARTS_AR.match(DIAC.sub("", p)) and len(cur) > 120) or len(cur) > 1600:
            out.append(cur)
            cur = p
        else:
            cur = (cur + " " + p).strip()
    if cur:
        out.append(cur)
    final = []
    for a in out:
        if len(a) <= 2200:
            final.append(a)
        else:
            final += re.split(r"(?<=[.؟!])\s+(?=و?(?:أخبرنا|حدثنا|حدثني|أخبرني|حكي|حكى|بلغني|بلغنا|وقيل|قيل|ومن ذلك|وكان|كان) )", a)
    return final


def gutenberg_paragraphs(book_id):
    s = open(gutenberg(book_id), encoding="utf-8", errors="ignore").read()
    s = s[s.find("*** START OF"):s.find("*** END OF")]
    return [re.sub(r"\s+", " ", html.unescape(re.sub(r"<[^>]+>", "", p))).strip()
            for p in re.findall(r"<p[^>]*>(.*?)</p>", s, flags=re.S)]


def arab():
    items, why = [], collections.Counter()
    for book, (repo, path) in OPENITI_BOOKS.items():
        raw = openiti_anecdotes(openiti(repo, path))
        if book == "كليلة ودمنة":  # the fables open with «زعموا أن»
            raw = [x for a in raw for x in re.split(r"(?=زعموا أن)", a)]
        got = 0
        for a in raw:
            plain = DIAC.sub("", a)
            if not 160 <= len(plain) <= 2200:
                why["length"] += 1; continue
            if (plain.count("...") >= 2 or plain.count("(") >= 4 or "%~%" in plain
                    or ("«" in plain[:400] and plain.count("«") >= 3)):
                why["verse"] += 1; continue
            if RELIG_AR.search(plain):
                why["religious"] += 1; continue
            if UNSAFE_AR.search(plain):
                why["unsuitable"] += 1; continue
            if book != "كليلة ودمنة" and not STARTS_AR.match(plain):
                why["starts mid-story"] += 1; continue
            if not re.search(r"فقال|قال|فقالت|قالت", plain):
                why["no dialogue"] += 1; continue
            items.append({"title": "", "src": book, "text": plain[:1800]})
            got += 1
        log(f"  openiti {book}: {len(raw)} -> {got}")
    # classical proverbs with their meaning and story (the colloquial Egyptian ones are written with «»)
    pv = 0
    for r in hf_parquet("tahaalselwii/arabic-proverbs-collection").itertuples():
        prov, exp = str(r[1]).strip(), str(r[2]).strip()
        if "«" in prov or "\n" in prov or len(prov) > 90:
            why["colloquial/long proverb"] += 1; continue
        pp, pe = DIAC.sub("", prov), DIAC.sub("", exp)
        if len(pe) < 40:
            why["proverb without explanation"] += 1; continue
        if RELIG_AR.search(pp + " " + pe) or UNSAFE_AR.search(pp + " " + pe):
            why["proverb filtered"] += 1; continue
        items.append({"title": pp, "src": "مجمع الأمثال", "text": re.sub(r"⦗\d+⦘", "", pe)[:900]})
        pv += 1
    log(f"  proverbs: {pv}")
    # Juha / Nasreddin: Wesselski's collection (German, numbered anecdotes) and Borrow's Turkish Jester (English)
    juha = 0
    for bid in (54690, 54691):
        ps, i = gutenberg_paragraphs(bid), 0
        while i < len(ps):
            if re.fullmatch(r"\d{1,3}\.", ps[i]):
                j, body = i + 1, []
                while j < len(ps) and not re.fullmatch(r"\d{1,3}\.", ps[j]) and not re.match(r"^\d{1,3}\. \w+, ", ps[j]):
                    if not re.fullmatch(r"\d+", ps[j]):
                        body.append(ps[j])
                    j += 1
                t = re.sub(r"^([A-ZÄÖÜ])([A-ZÄÖÜ])", lambda m: m.group(1) + m.group(2).lower(), " ".join(body))
                if 60 <= len(t) <= 2500 and not re.search(r"\bNr\.|\bS\. \d", t[:200]):
                    if DE_BAD.search(t):
                        why["juha filtered"] += 1
                    else:
                        items.append({"title": "", "src": "نوادر جحا (Wesselski)", "text": t}); juha += 1
                i = j
            else:
                i += 1
    for t in gutenberg_paragraphs(16244):
        if 80 <= len(t) <= 2500 and ("Cogia" in t or "Nasr" in t):
            if EN_JUHA_BAD.search(t):
                why["juha filtered"] += 1
            else:
                items.append({"title": "", "src": "نوادر جحا (Borrow)", "text": t}); juha += 1
    log(f"  juha: {juha}")
    for bid, src, lvl in ((30577, "حكايات المقهى التركي", "h2"), (20916, "ألف ليلة وليلة", "h2"),
                          (128, "ألف ليلة وليلة", "h3"), (34206, "ألف ليلة وليلة", "h3")):
        for x in split_book(bid, src, lvl):
            if EN_JUHA_BAD.search(x["title"]) or len(EN_JUHA_BAD.findall(x["text"])) > 4:
                why["tale filtered"] += 1; continue
            items.append({"title": x["title"], "src": src, "text": x["text"][:9000]})
    seen, out = set(), []
    for x in items:
        k = re.sub(r"\W", "", x["title"] + x["text"][:120])
        if k in seen:
            why["duplicate"] += 1; continue
        seen.add(k)
        out.append(x)
    log(f"  arab: {len(out)} {dict(why)}")
    return out


# ------------------------------------------------------------------ 4. how is it made
MAKE_LISTS = ["List of breads", "List of desserts", "List of candies", "List of toys", "List of Middle Eastern dishes",
              "List of snack foods", "List of cakes", "List of pastries", "List of building materials", "List of sweet breads",
              "List of food preparation utensils", "List of glassware"]


def make():
    names = []
    for line in wikipedia("List of How It's Made episodes").splitlines():  # | 1-01 || 1 || Seg A || Seg B || Seg C || Seg D
        if line.startswith("|") and "||" in line:
            cells = [c.strip() for c in line.strip("| ").split("||")]
            if len(cells) >= 3 and re.match(r"^\d+-\d+", cells[0]):
                for c in cells[2:]:
                    c = re.sub(r"\s*\(.*?\)", "", wiki_clean(re.sub(r"^.*\|\s*", "", c) if "colspan" in c else c)).strip(" .")
                    if c and len(c) < 60:
                        names.append(c)
    for page in MAKE_LISTS:
        lines = wikipedia(page).splitlines()
        for i, line in enumerate(lines):
            s, cand = line.strip(), None
            if s.startswith("*") and "[[" in s[:6]:
                m = re.match(r"^\*+\s*'*\[\[(?:[^|\]]*\|)?([^\]]+)\]\]", s)
                cand = m.group(1) if m else None
            elif s.startswith("|") and not s.startswith(("|-", "|}")) and i > 0 and lines[i - 1].strip().startswith("|-"):
                m = re.match(r"^\|\s*(?:[^|\[]*\|\s*)?'*\[\[(?:[^|\]]*\|)?([^\]]+)\]\]", s)
                cand = m.group(1) if m else None
            if cand:
                c = wiki_clean(cand)
                if 2 < len(c) < 45 and not re.search(r"\b(list|category|file|image|cuisine)\b", c, re.I):
                    names.append(c)
    out, seen, why = [], set(), collections.Counter()
    for c in names:
        k = re.sub(r"\W", "", c.lower())
        if k in seen:
            why["duplicate"] += 1; continue
        seen.add(k)
        if MAKE_BAD.search(c + " ") or re.search(r"colspan|rowspan|style=", c):
            why["filtered"] += 1; continue
        out.append({"title": c, "src": "", "text": ""})
    log(f"  make: {len(out)} {dict(why)}")
    return out


# ------------------------------------------------------------------ 5. amazing-fact subjects
# Wikipedia's vital-article lists (the articles every encyclopedia should have), so every subject is well documented and
# the engine can read its article when it writes the episode. Per list: the Arabic subject group and the headings kept
# (None = all) and dropped. Entries are subjects only; the engine fetches the article text at episode time.
FACT_LISTS = [
    ("Wikipedia:Vital articles/Level 5/Biology and health sciences/Animals", "حيوان", None,
     r"Animal: General|Basics|General classification|Ediacaran|Ecdysozoa|Lophotrochozoa|Platyzoa|Porifera"),
    ("Wikipedia:Vital articles/Level 5/Biology and health sciences/Plants", "نبات",
     r"Flowering plants|Seed plants|Ferns|Bryophytes|Conifers|Pinaceae|Cupressaceae|Edible fungi|Lichens",
     r"Poisonous|Cannabaceae|Prokaryotes|Viruses|Other eukaryotes|Obsolete"),
    ("Wikipedia:Vital articles/Level 5/Physical sciences/Earth science", "أرض وطبيعة",
     r"Biomes|Forests|Grasslands|Wetlands|Aquatic|Marine|Freshwater|Atmosphere|optics|Meteorology|Clouds|Precipitation|"
     r"circulation|Storms|electricity|cyclones|Winds|Seasons|Specific geologic|Native element|Silica minerals|Igneous|"
     r"Sedimentary|Metamorphic|Volcanology|Internal structure|Tectonic plates|Landforms|Aeolian|Caves|Fluvial|Glacial|"
     r"Montane|coastal|erosional|Volcanic|Water|Oceanography|Glaciology|Hydrology|Lakes|River",
     r"Climate change|Humans and the environment|Paleo|Geochronology|timescale|Precambrian|Phanerozoic|Artificial"),
    ("Wikipedia:Vital articles/Level 4/Physical sciences", "فضاء وعلوم",
     r"Solar System|Notable stars|Notable galaxies|Notable nebulae|Other notable objects|Constellations|Planetary science|"
     r"Observational astronomy|Chemical elements$|Light|Temperature",
     r"Radioactivity"),
    ("Wikipedia:Vital articles/Level 4/Biology and health sciences", "جسم الإنسان",
     r"Circulatory|Digestive|Muscular|Nervous|Integumentary|Respiratory|Skeletal|Urinary|Animal: General",
     r"Reproductive"),
    ("Wikipedia:Vital articles/Level 4/Technology", "اختراع وآلة",
     r"Household appliances|Hand tools|Measuring instruments|Artist's tools|Timekeeping|Navigation|Optical instruments|"
     r"Road transport|Animal-powered|Trains|Aviation|Maritime transport|Crewed spacecraft|Uncrewed spacecraft|"
     r"Computer hardware|Building materials|Farm and garden",
     r"Military|Weapons|Ammunition|Explosive|Incendiary|Melee|Projectile|Artillery|Medical|Naval warfare"),
    ("Wikipedia:Vital articles/Level 5/Everyday life", "أكل وأشياء البيت",
     r"Cooking, food and drink|Basics|Cuisine|Food preparation|Cooking$|Cooking oils|Bread|Noodles|Rice dishes|Beef|Poultry|"
     r"Seafood|Fish as food|Dairy|Cheese|Milk substitutes|Herbs and condiments|condiments|Food types|Soups|Confectionery|"
     r"Cold drinks|Drinking water|Juice|Soft drink|Other cold drinks|Hot drinks|Coffee|Tea|Other hot drinks|"
     r"Household items|Furniture|Cooking and eating|Cookware|Cutlery|Tableware|Food storage|Footwear|Headgear",
     r"Pork|Alcoholic|Beer|Wine|Cocktails|Liquor|Underwear|Sexuality|Family|Kinship|Marriage|Parenting|Stages of life|"
     r"Cosmetics|Meat alternatives|Cuisine"),
]
FACT_BAD = re.compile(
    r"\b(pigs?|boars?|swine|pork|ham|bacon|lard|gelatin|hog|warthog|babirusa|peccary|wine|beer|vodka|whisk(e)?y|rum|liquor|"
    r"cocktail|alcohol\w*|tobacco|cigar\w*|cannabis|hemp|hops|opium|poppy|coca|khat|kava|tequila|sake|cider|brandy|gin|"
    r"absinthe|mead|penis|vagina|uterus|testic\w*|ovary|sperm|breast|prostate|vulva|condom|sex\w*|porn\w*|nude|"
    r"underwear|lingerie|bikini|weapon\w*|gun|rifle|pistol|bomb\w*|missile|grenade|nuclear|uranium|plutonium|radioactiv\w*|"
    r"virus|disease|parasit\w*|tapeworm|louse|lice|leech|tick|bed ?bug|cockroach|maggot|scorpion|cross|church|temple|"
    r"mosque|cathedral|idol|god|goddess|deity|devil|demon|witch\w*|vampire|zombie|ghost|skull|corpse|dead|death|"
    r"blood|poison\w*|venom\w*|cannibal\w*|slave\w*|execution|torture|hunting|whaling|bullfight\w*|circus|zoo|"
    r"censer|incense|laboratory|kosher|halal|jewish|christian\w*|islamic|hindu\w*|buddhis\w*|cuisines?)\b", re.I)
TAXON = re.compile(r"^[A-Z][a-z]+(idae|inae|iformes|formes|ptera|poda|morpha|morphae|ata|acea|aceae|ales|phyta|opsida|"
                   r"oidea|ini|ina|zoa|cetes|mycota|phyceae|ota|ia|ida)$")
LATIN2 = re.compile(r"^[A-Z][a-z]+ [a-z]+(us|um|is|ae|ii|ensis|ica|icus|ata|oides|ina|ana|iae|orum|ium)$")


def facts():
    out, seen, why = [], set(), collections.Counter()
    for page, group, keep, drop in FACT_LISTS:
        heads, n0 = [], len(out)
        for line in wikipedia(page).splitlines():
            h = re.match(r"^(=+)\s*(.*?)\s*=+\s*$", line)
            if h:
                lvl = len(h.group(1))
                title = re.sub(r"<[^>]+>|\{\{.*?\}\}", "", h.group(2)).strip()
                heads = [x for x in heads if x[0] < lvl] + [(lvl, title)]
                continue
            if not line.startswith("#"):
                continue
            m = re.search(r"(''+)?\[\[([^\]|#]+)(?:\|[^\]]*)?\]\]", line)
            if not m or m.group(2).startswith(("Wikipedia:", "File:", "Category:")):
                continue
            path = " / ".join(t for _, t in heads)
            if keep and not any(re.search(keep, t, re.I) for _, t in heads):
                why["heading not kept"] += 1; continue
            if drop and re.search(drop, path, re.I):
                why["heading dropped"] += 1; continue
            t = m.group(2).strip()
            name = re.sub(r"\s*\(.*?\)", "", t).strip()
            italic = bool(m.group(1)) and len(m.group(1)) == 2
            if italic and "Dinosaur" not in path:
                why["latin genus"] += 1; continue
            if TAXON.match(name) or LATIN2.match(name) or re.search(r"\d", name) or len(name) < 3:
                why["latin or odd"] += 1; continue
            if FACT_BAD.search(name) or FACT_BAD.search(t):
                why["filtered"] += 1; continue
            k = re.sub(r"\W", "", name.lower())
            if k in seen:
                why["duplicate"] += 1; continue
            seen.add(k)
            out.append({"title": t, "src": group, "text": ""})
        log(f"  fact {group}: {len(out) - n0}")
    log(f"  fact: {len(out)} {dict(why)}")
    return out


# ------------------------------------------------------------------ 6. true or false (2026-12-24)
# Wikipedia's list of common misconceptions (science part): each bullet states the truth against a popular belief and is
# sourced there. Only animals, plants, earth and weather, food, space and physics; never evolution, health or astrology.
MYTH_SECTIONS = {"Mammals": "حيوان", "Birds": "حيوان", "Other vertebrates": "حيوان", "Invertebrates": "حيوان",
                 "Plants": "نبات", "Earth and environmental sciences": "أرض وطبيعة", "Nutrition, food, and drink": "أكل",
                 "Astronomy and spaceflight": "فضاء", "Physics": "علوم"}
MYTH_BAD = re.compile(r"\b(astrolog\w*|horoscope|detox\w*|cancer|disease|diet|weight|toxin\w*|calorie\w*|cholesterol|"
                      r"alcohol\w*|drunk|beer|wine|vodka|drug\w*|medic\w*|vaccin\w*|sex\w*|evolution\w*|darwin|religio\w*|"
                      r"god|bible|church|pig|pork|death|die|dies|died|kill\w*|blood|obes\w*|overweight|underweight|metabolism)\b", re.I)


def wiki_plain(t):
    t = re.sub(r"<ref[^>]*/>", "", t)
    t = re.sub(r"<ref[^>]*>.*?</ref>", "", t, flags=re.S)
    for _ in range(3):
        t = re.sub(r"\{\{[^{}]*\}\}", "", t)
    t = re.sub(r"\[\[(?:File|Image):(?:[^\[\]]|\[\[[^\]]*\]\])*\]\]", "", t)
    t = re.sub(r"^thumb\|.*?\]\]", "", t)
    t = re.sub(r"\[\[(?:[^\]|]*\|)?([^\]]*)\]\]", r"\1", t)
    t = re.sub(r"\[https?://\S+ ([^\]]*)\]", r"\1", t)
    t = re.sub(r"'{2,}|<[^>]+>", "", t)
    return re.sub(r"\s+", " ", t).strip()


def myths():
    out, why, cur = [], collections.Counter(), None
    for line in wikipedia("List of common misconceptions about science, technology, and mathematics").splitlines():
        h = re.match(r"^(=+)\s*(.*?)\s*=+\s*$", line)
        if h:
            n, name = len(h.group(1)), h.group(2)
            if n <= 3:
                cur = name if name in MYTH_SECTIONS else None
            elif name == "Alcohol":
                cur = None
            continue
        if not cur or not line.startswith("*") or line.startswith("**"):
            continue
        t = wiki_plain(line.lstrip("* "))
        if len(t) < 60:
            why["short"] += 1
            continue
        if MYTH_BAD.search(t):
            why["filtered"] += 1
            continue
        out.append({"title": t[:90], "src": MYTH_SECTIONS[cur], "text": t[:1500]})
    log(f"  myth: {len(out)} {dict(why)}")
    return out


# ------------------------------------------------------------------ 7. what the old Arab books said about animals
# al-Damiri's Hayat al-Hayawan al-Kubra (an alphabetical dictionary of animals that quotes al-Jahiz and others) and the
# animal part of al-Qazwini's Aja'ib al-Makhluqat (OpenITI, public domain). Per animal only the opening description:
# rulings, proverbs, dream meanings, medicinal "properties", verses, reports and anything religious or unsafe are left out.
HERITAGE_BOOKS = {
    "حياة الحيوان الكبرى للدميري": ("0825AH", "data/0808MuhammadDamiri/0808MuhammadDamiri.HayatHayawanKubra/"
                                              "0808MuhammadDamiri.HayatHayawanKubra.Shamela0010664-ara1", r"^### \| (.+?):?\s*$",
                                    "### | باب الهمزة"),
    "عجائب المخلوقات للقزويني": ("0700AH", "data/0682ZakariyaQazwini/0682ZakariyaQazwini.CajaibMakhluqat/"
                                           "0682ZakariyaQazwini.CajaibMakhluqat.Masaha004844-ara1.completed",
                                 r"^### \|\|\| \((.+?)\)\s*$", ""),
}
HERITAGE_SKIP = re.compile(r"^(الحكم|الأمثال|التعبير|الخواص|غريبة|عجيبة|فائدة|خاتمة|تتمة|فصل|باب|الجزء|المقدمة|خلافة|ومن|وأما|"
                           r"الإنسان|إنسان|طبيخ)")
HERITAGE_BAD = re.compile(r"الله|رسول|النبي|صلى|السلام|رضي|حديث|روى|روي|رواه|الصحيح|أخرج|القرآن|آية|سورة|تعالى|الجن|جان|شيطان|"
                          r"سليمان|ملك|الرؤيا|رؤيا|المنام|يحرم|يحل|حرام|حلال|أكله|أكلها|لحمه|لحمها|الفقه|الشافعي|مالك|الإمام|"
                          r"دواء|ينفع|علاج|يبرئ|شرب|سقي|طلي|علق|نجس|طاهر|التيمم|الكعبة|مسجد|صلاة|كفر|اليهود|النصارى|"
                          r"بفتح|بضم|بكسر|المعجمة|المهملة|المشددة|الساكنة|جمعه|الجمع|"
                          r"\.\.\.|«|قال الشاعر|وأنشد|شعر|عشق|نكاح|سفاد|يسفد|فرج|بول|زبل|روث|سحر|طلسم|ابن آدم|افترس|تفترس|مات|يموت|"
                          r"سيبويه|الأصمعي|ولا تقل|من لفظه|للأنثى|للذكر|محركة|مصغر|معروف|زكاة|حكمه|ركبها|ركبه|حملت|تحمل من|أكلته|ويجمع|جمع |"
                          r"الكسائي|البيت|منصوب|مرفوع|منقوطة|معجمة|مهملة|ساكنة|مفتوحة|مضمومة|المهر")


def heritage_entries(path, head_re, start=""):
    """{name: description}: an entry runs from its heading to the next heading of any kind; nothing before `start`."""
    out, name, buf, on = {}, None, [], not start
    for line in open(path, encoding="utf-8"):
        line = line.rstrip("\n")
        if not on:
            on = line.strip() == start
            continue
        if line.startswith("### "):
            if name and buf:
                out.setdefault(name, " ".join(buf))
            m = re.match(head_re, line)
            nm = DIAC.sub("", m.group(1)).strip(" :()") if m else ""
            name = (nm if nm and not HERITAGE_SKIP.match(nm) and len(nm) <= 25 and not re.search(r"\d| في |^و", nm)
                    else None)
            buf = []
            continue
        if name and (line.startswith("# ") or line.startswith("~~")) and "PageV" not in line:
            buf.append(line[2:].strip())
    if name and buf:
        out.setdefault(name, " ".join(buf))
    return out


def heritage():
    out, why = [], collections.Counter()
    for book, (repo, path, head_re, start) in HERITAGE_BOOKS.items():
        got = 0
        for name, text in heritage_entries(openiti(repo, path), head_re, start).items():
            t = re.sub(r"ms\d+|«\d+»|\(\d+\)|\s+", " ", DIAC.sub("", text)).strip(" ،,.:")
            keep = []
            for sent in re.split(r"(?<=[.؛:])\s+", t):
                if HERITAGE_BAD.search(sent) or RELIG_AR.search(sent) or UNSAFE_AR.search(sent):
                    if keep:
                        break               # the description is over once a report, ruling or verse starts
                    continue
                keep.append(sent)
                if sum(len(k) for k in keep) > 600:
                    break
            while keep and keep[-1].rstrip().endswith(":"):
                keep.pop()                  # «وقال الجاحظ:» with the quote cut away
            desc = " ".join(keep).strip()
            if len(desc) < 70:
                why["no clean description"] += 1
                continue
            out.append({"title": name, "src": book, "text": desc[:900]})
            got += 1
        log(f"  heritage {book}: {got}")
    log(f"  heritage: {len(out)} {dict(why)}")
    return out


# ------------------------------------------------------------------ write
def write(pool, rows, out_dir):
    path = os.path.join(out_dir, f"{pool}.jsonl.gz")
    ids = set()
    with gzip.open(path, "wt", encoding="utf-8", compresslevel=9) as f:
        for x in rows:
            ident = pool[0] + hashlib.sha1((x.get("title", "") + "|" + x.get("text", "")[:300]).encode()).hexdigest()[:9]
            if ident in ids:
                continue
            ids.add(ident)
            f.write(json.dumps({"i": ident, "t": x.get("title", ""), "s": x.get("src", ""), "x": x.get("text", "")},
                               ensure_ascii=False) + "\n")
    log(f"{pool}: {len(ids)} entries, {os.path.getsize(path) // 1024} KB -> {path}")
    return len(ids)


def main():
    global CACHE
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", default="cache")
    ap.add_argument("--out", default="library")
    ap.add_argument("--only", default="", help="comma-separated pools to rebuild alone: myth, heritage")
    a = ap.parse_args()
    CACHE = a.cache
    os.makedirs(a.out, exist_ok=True)
    if a.only:
        build = {"myth": myths, "heritage": heritage}
        log("total entries:", sum(write(p, build[p](), a.out) for p in a.only.split(",")))
        return
    log("world tales and legend books...")
    world, legend_books = world_and_legend_books()
    log("legends...")
    leg = legend_books + legends()
    log("arabic and eastern tales...")
    ar = arab()
    log("how is it made...")
    mk = make()
    log("amazing-fact subjects...")
    fc = facts()
    total = sum(write(p, rows, a.out) for p, rows in (("world", world), ("legend", leg), ("arab", ar), ("make", mk),
                                                     ("fact", fc)))
    log("total entries:", total)


if __name__ == "__main__":
    main()
