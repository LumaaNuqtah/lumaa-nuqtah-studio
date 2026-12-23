"""The engine's story libraries, kept as compressed files in library/ (one JSON line per entry: i id, t title, s source,
x text):

- world.jsonl.gz  world tales and fables: Aesop, Phaedrus, Grimm, Andersen, Perrault, Andrew Lang's fairy books, Jacobs,
                  Jataka, Norse, Russian, Japanese, Filipino, African, Australian... (Project Gutenberg), D. L. Ashliman's
                  folktexts (Hugging Face jstonge1/folktales) and Andersen (monurcan/andersen_fairy_tales)
- legend.jsonl.gz legendary creatures and mythical objects (Wikipedia lists) and legend books (Gutenberg)
- arab.jsonl.gz   Juha (Wesselski's collection and Borrow's Turkish Jester), the Arabian Nights, Turkish coffee-house tales,
                  Kalila wa Dimna, Ibn al-Jawzi's Akhbar al-Adhkiya and Akhbar al-Hamqa, al-Jahiz's al-Bukhala,
                  al-Tanukhi's al-Faraj ba'd al-Shidda (OpenITI) and classical Arabic proverbs with their stories
                  (tahaalselwii/arabic-proverbs-collection)
- make.jsonl.gz   things whose making makes an episode: the How It's Made product list, breads, sweets, pastries, snacks,
                  toys, materials and glassware (Wikipedia lists) and Saudi everyday and heritage things
- fact.jsonl.gz   subjects for amazing-fact episodes from Wikipedia's vital-article lists: animals, plants, earth and
                  weather, space and the elements, the human body, inventions and machines, food and things at home.
                  Subjects only (t = the English Wikipedia article title, s = the Arabic subject group); the engine reads
                  the article when it writes the episode, so every fact comes from the encyclopedia text

Only public-domain texts; entries with religious, violent, drinking, pork or adult content were filtered out when the
files were built. Every episode takes one entry plus one way of telling it, and that pair is never used again (it is
saved in the episode's hidden line and in data/history.jsonl); the same entry also waits at least 120 episodes.
Entry ids come from the entry's own text, so adding entries later never changes the ids of the old ones.
"""
import gzip
import json
import os

LIB_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "library")

TALE_ANGLES = [
    "الحكاية الأصلية كما هي، وزوزو وكيكي يمثلون أدوارها",
    "الحكاية من وجهة نظر شخصية ثانوية فيها",
    "الحكاية تصير اليوم في مدينة سعودية بنفس الأحداث",
    "ماذا لو تغيرت لحظة وحدة في الحكاية؟",
    "وش صار بعد نهاية الحكاية المعروفة",
    "الحكاية بالمقلوب: اللي كان غلطان يتعلم ويصير بطل",
    "زوزو وكيكي يدخلون الحكاية بالغلط ويغيرون نهايتها",
    "كيكي تحكيها لزوزو وتغير تفاصيلها على مزاجها، وزوزو يصحح لها",
]

MAKE_ANGLES = [
    "رحلة الشي من أصله لين يوصل يدينا، خطوة خطوة",
    "زوزو وكيكي يصغرون ويمشون داخل المصنع مع الشي",
    "الشي نفسه يحكي قصته: كيف انصنع",
    "كيكي تتحدى زوزو يرتب خطوات الصنع، وكل خطوة فيها مفاجأة",
    "زمان كيف كان الناس يسوونه، واليوم كيف ينصنع",
    "سؤال غريب عن الشي، وجوابه ينكشف في آخر الرحلة",
]

FACT_ANGLES = [
    "أغرب حقيقة عنه، اللي تخلي الواحد يقول: مستحيل!",
    "سر في جسمه أو شكله أو تركيبه يخليه يسوي شي ما نقدر نسويه",
    "ليش هو كذا؟ سؤال يسأله كل طفل وجوابه مدهش",
    "رقم قياسي أو شي ما يسويه غيره (إذا مذكور في النص)",
    "شي يعتقده الناس عنه وهو غلط، والحقيقة أغرب",
    "مقارنة مدهشة بينه وبين شي نعرفه في البيت",
    "كيف يعيش أو يشتغل من الداخل، خطوة خطوة",
    "فايدة له ما نتوقعها للإنسان أو الطبيعة",
]

# Riddles take their answer from library/fact (a well-known animal or thing of nature) and their clues from its article.
RIDDLE_ANGLES = [
    "كيكي تعطي زوزو ثلاث تلميحات، كل وحدة أوضح من اللي قبلها",
    "زوزو يخمن بعد كل تلميحة، ويقرب من الجواب شوي شوي",
    "اللغز يبدأ بأغرب صفة فيه، وبعدها تلميحات عن شكله ومكان عيشه",
    "تحدي: مين يعرف الجواب أول، زوزو ولا المشاهدين؟",
    "اللغز على لسانه هو: أنا مين؟ وكيكي تقرأ تلميحاته",
    "تلميحات عن أكله وبيته وحركته، والجواب في الآخر",
]

# Which library a tale episode comes from (owner 2026-12-23: legends first); "fantasy" (open-ended place + thing +
# twist mixes) is off.
STORY_POOLS = {
    "fantasy": ("خيالية", 0),
    "world": ("عالمية", 20),
    "legend": ("أسطورة", 60),
    "arab": ("عربية", 20),
}

_CACHE = {}


def load_pool(name):
    """All entries of one library as dicts {i, t, s, x}; [] if the file is missing or broken."""
    if name not in _CACHE:
        rows = []
        try:
            with gzip.open(os.path.join(LIB_DIR, f"{name}.jsonl.gz"), "rt", encoding="utf-8") as f:
                for line in f:
                    try:
                        d = json.loads(line)
                    except ValueError:
                        continue
                    if d.get("i") and (d.get("t") or d.get("x")):
                        rows.append(d)
        except (OSError, EOFError):
            rows = []
        _CACHE[name] = rows
    return _CACHE[name]
