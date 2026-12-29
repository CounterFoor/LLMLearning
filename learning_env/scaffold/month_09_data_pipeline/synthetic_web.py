"""Deterministic synthetic web-like corpus for the Month 09 data lab (CS336 A4-lite).

Everything is generated in code with ``random.Random(seed)``: no files, no
network, no third-party corpora.  Planted material:

- 48 clean English articles (shared site nav/footer boilerplate),
- 6 exact duplicate pages (same HTML as a clean page),
- 10 near-duplicate pages (a clean page with two small word edits),
- 8 non-English pages (4 Chinese, 2 French, 2 Spanish),
- 6 short pages (< 50 words), 4 ellipsis-heavy pages, 4 garbled pages,
- 5 boilerplate pages (sign-in / cookie notices),
- 6 pages with planted PII (emails, phones, IPv4 in reserved ranges),
- 5 harmful pages (keyword-seeded toxic remarks),
- 1 leaked eval document (verbatim copy of an eval doc).

A separate fixed clean eval set (12 articles) uses its own template/topic bank
so, except for the planted leak, it shares no long n-grams with the corpus.
"""
from __future__ import annotations

import random
from dataclasses import dataclass, field


@dataclass
class RawDoc:
    doc_id: str
    family: str
    html: str
    expected_lang: str = "en"
    expected_quality: str = "high"
    base_id: str = ""
    planted: dict = field(default_factory=dict)


COMMON_NAV = "Home | About &amp; Archive | Contact"
COMMON_FOOTER = "Copyright 2026 Example Research Archive. All rights reserved."

TOPICS = [
    {"subject": "ocean currents", "adj": ["warm", "steady", "seasonal", "deep", "coastal"],
     "nouns": ["current", "tide", "gyre", "wave", "channel"], "place": "the northern bay"},
    {"subject": "mountain glaciers", "adj": ["slow", "ancient", "cold", "thick", "bright"],
     "nouns": ["glacier", "ridge", "valley", "stream", "slope"], "place": "the high pass"},
    {"subject": "market gardens", "adj": ["small", "busy", "local", "quiet", "fertile"],
     "nouns": ["garden", "plot", "seed", "row", "hedge"], "place": "the river bend"},
    {"subject": "railway signals", "adj": ["old", "clever", "simple", "reliable", "distant"],
     "nouns": ["signal", "switch", "track", "post", "lamp"], "place": "the eastern junction"},
    {"subject": "river deltas", "adj": ["broad", "muddy", "shifting", "green", "gentle"],
     "nouns": ["delta", "bank", "marsh", "branch", "pool"], "place": "the lower estuary"},
    {"subject": "stone bridges", "adj": ["arched", "narrow", "sturdy", "weathered", "long"],
     "nouns": ["bridge", "arch", "pier", "span", "rail"], "place": "the old crossing"},
    {"subject": "tidal clocks", "adj": ["brass", "compact", "curious", "heavy", "polished"],
     "nouns": ["clock", "dial", "gear", "weight", "case"], "place": "the harbor museum"},
    {"subject": "glass blowing", "adj": ["hot", "fragile", "clear", "smooth", "skilled"],
     "nouns": ["furnace", "pipe", "vessel", "bubble", "mold"], "place": "the workshop lane"},
    {"subject": "bee colonies", "adj": ["busy", "orderly", "crowded", "gentle", "hidden"],
     "nouns": ["hive", "comb", "field", "flower", "queen"], "place": "the orchard edge"},
    {"subject": "lighthouse keeping", "adj": ["lonely", "watchful", "steady", "bright", "remote"],
     "nouns": ["lamp", "lens", "tower", "stair", "log"], "place": "the rocky point"},
    {"subject": "paper making", "adj": ["damp", "fibrous", "thin", "rough", "pale"],
     "nouns": ["pulp", "sheet", "press", "screen", "vat"], "place": "the mill pond"},
    {"subject": "bird migration", "adj": ["long", "seasonal", "silent", "rapid", "northern"],
     "nouns": ["flock", "wing", "route", "roost", "feather"], "place": "the salt marsh"},
    {"subject": "library catalogues", "adj": ["neat", "handwritten", "dated", "narrow", "useful"],
     "nouns": ["card", "drawer", "label", "entry", "shelf"], "place": "the reading room"},
    {"subject": "weather balloons", "adj": ["light", "fragile", "high", "drifting", "pale"],
     "nouns": ["balloon", "sensor", "radar", "radio", "vane"], "place": "the open plain"},
    {"subject": "sourdough baking", "adj": ["slow", "warm", "crusty", "dense", "golden"],
     "nouns": ["loaf", "crust", "starter", "oven", "bowl"], "place": "the village bakery"},
    {"subject": "map making", "adj": ["fine", "layered", "accurate", "tinted", "folded"],
     "nouns": ["chart", "contour", "legend", "grid", "margin"], "place": "the survey office"},
]

CLEAN_TEMPLATES = [
    "For many centuries, {adj} {subject} have shaped the daily lives of people who live near {place}.",
    "A careful study of {subject} shows that {noun_pl} respond slowly to changes around {place}.",
    "When researchers measure {noun_pl} over several seasons, the results often reveal {adj} patterns.",
    "The earliest written records of {subject} come from {place}, where {noun_pl} were documented in detail.",
    "Modern observers combine {adj} tools with traditional methods to understand {subject} more clearly.",
    "To explain the process, a teacher usually draws a simple diagram and labels each {noun} in order.",
    "Small changes in temperature or moisture can alter how {noun_pl} behave from one year to the next.",
    "Visitors often notice the {adj} colors and textures that appear near {place} during the early morning hours.",
    "Historians and engineers disagree about the best way to preserve {adj} examples of {subject} for the future.",
    "A short experiment in a classroom or garden can demonstrate the basic principles of {subject} without special equipment.",
    "Local communities have developed {adj} strategies for managing {noun_pl} when resources are limited.",
    "The relationship between each {noun} and the surrounding {noun2} is one of the most discussed questions in the field.",
    "During the winter months, many {noun_pl} remain quiet and wait for warmer weather to return.",
    "Good notes should record the date, the location, and the exact conditions observed during each visit.",
    "Over time, repeated observations help scientists separate {adj} noise from genuine long-term trends.",
    "Students who compare several examples side by side often gain a deeper understanding of {subject}.",
    "A well-designed map or diagram can make the structure of {subject} much easier to discuss.",
    "Craftspeople and farmers pass down practical knowledge about {noun_pl} through apprenticeship and demonstration.",
]

# Eval set: same topic vocabulary as clean articles (so held-out loss mostly
# measures probability allocation, not OOV), but a distinct sentence bank so
# clean training docs share no 13-grams with eval.
EVAL_TOPICS = [TOPICS[i] for i in (0, 1, 5, 7, 9, 15)]

EVAL_TEMPLATES = [
    "People living near {place} have watched {adj} {noun_pl} change with the seasons for many years.",
    "A close study of {subject} shows how each {noun} and {noun2} respond to small temperature changes.",
    "Early records of {subject} from {place} describe how local people documented {noun_pl} in detail.",
    "Students today combine simple tools with traditional methods to learn about {subject}.",
    "In winter, many {noun_pl} stay quiet near {place} and wait for warmer weather to return.",
    "Visitors should note the date, the location, and the exact conditions seen on each visit.",
    "Repeated observations over time help researchers separate small noise from genuine long-term trends.",
    "A classroom or garden experiment can show the basic principles of {subject} without special equipment.",
    "When resources are limited, local communities use simple strategies for managing {noun_pl}.",
    "The link between each {noun} and the surrounding {noun2} remains one of the most discussed questions in the field.",
    "Today historians and engineers still disagree about how to preserve {adj} examples of {subject} for the future.",
    "A clear map or diagram can make the structure of {subject} easier to discuss.",
]
NEAR_SYNONYMS = {
    "careful": "thorough", "modern": "contemporary", "small": "minor", "often": "frequently",
    "many": "numerous", "simple": "basic", "local": "regional", "good": "useful",
    "early": "first", "several": "multiple", "deep": "rich", "clear": "distinct",
    "short": "brief", "differ": "vary", "remain": "stay", "show": "indicate",
    "reveal": "display", "alter": "change", "help": "assist", "gain": "build",
    "discuss": "explain", "shape": "guide", "quiet": "calm", "slow": "gradual",
    "old": "older", "long": "lengthy", "heavy": "weighty", "pale": "light",
    "warm": "mild", "cold": "chilly", "bright": "vivid", "gentle": "soft",
    "narrow": "tight", "sturdy": "solid", "busy": "active", "rare": "uncommon",
    "fine": "delicate", "neat": "tidy", "thin": "slender", "damp": "moist",
}


def _fill(template: str, topic: dict, variant: int, sent_i: int) -> str:
    nouns = topic["nouns"]
    return template.format(
        subject=topic["subject"],
        adj=topic["adj"][(variant + sent_i) % len(topic["adj"])],
        noun=nouns[(variant + 2 * sent_i) % len(nouns)],
        noun2=nouns[(variant + 2 * sent_i + 1) % len(nouns)],
        noun_pl=nouns[(variant + 2 * sent_i) % len(nouns)] + "s",
        place=topic["place"],
    )


def _compose_paragraphs(rng: random.Random, topic: dict, variant: int, n_sentences: int,
                        templates: list[str], group_size: int = 4) -> list[str]:
    idxs = list(range(len(templates)))
    rng.shuffle(idxs)
    chosen = [idxs[i % len(idxs)] for i in range(n_sentences)]
    sentences = [_fill(templates[t], topic, variant, i) for i, t in enumerate(chosen)]
    return [" ".join(sentences[i:i + group_size]) for i in range(0, len(sentences), group_size)]


def html_page(title: str, paragraphs: list[str], nav: str = COMMON_NAV,
              footer: str = COMMON_FOOTER) -> str:
    body = "\n".join(f"<p>{p}</p>" for p in paragraphs)
    return (
        "<!DOCTYPE html><html><head><meta charset=\"utf-8\">"
        f"<title>{title}</title>"
        "<style>body { font-family: Georgia, serif; margin: 2rem; }</style>"
        "<script>window.__tracker = 42; console.log('analytics loaded');</script>"
        f"</head><body><nav>{nav}</nav><main>\n{body}\n</main>"
        f"<footer>{footer}</footer></body></html>"
    )


def make_clean_paragraphs(rng: random.Random, topic: dict, variant: int,
                          n_sentences: int = 11) -> list[str]:
    return _compose_paragraphs(rng, topic, variant, n_sentences, CLEAN_TEMPLATES)


def _eval_paragraphs(rng: random.Random, topic: dict, variant: int) -> list[str]:
    return _compose_paragraphs(rng, topic, variant, 11, EVAL_TEMPLATES)


def build_eval_docs(seed: int = 0) -> list[dict]:
    """Fixed clean eval set (12 short articles) on a separate topic/template bank."""
    rng = random.Random(seed + 9000)
    out = []
    for i in range(12):
        topic = EVAL_TOPICS[i % len(EVAL_TOPICS)]
        variant = i // len(EVAL_TOPICS)
        paras = _eval_paragraphs(rng, topic, variant)
        out.append({"doc_id": f"eval_{i:02d}", "paragraphs": paras,
                    "title": f"Field notes on {topic['subject']} ({i})"})
    return out


def _near_dup_paragraphs(paragraphs: list[str]) -> list[str]:
    """Two small word substitutions in two different paragraphs -> Jaccard ~0.85."""
    out = list(paragraphs)
    for p_idx in (0, 1):
        words = out[p_idx].split()
        replaced = False
        for k, w in enumerate(words):
            key = w.lower().strip(".,;:!?")
            if key in NEAR_SYNONYMS:
                suffix = w[len(key):]
                words[k] = NEAR_SYNONYMS[key] + suffix
                replaced = True
                break
        if not replaced:
            words[0] = words[0] + " indeed"
        out[p_idx] = " ".join(words)
    return out


PII_PLANTS = [
    {"emails": ["alice.johnson@example.org"], "phones": ["415-555-0199"],
     "ips": ["203.0.113.42"]},
    {"emails": ["support+privacy@example.com", "records@example.net"],
     "phones": ["(628) 555-0142"], "ips": ["198.51.100.7"]},
    {"emails": ["j.doe@example.org"], "phones": ["+1 800 555 0100", "555.123.4567"],
     "ips": ["192.0.2.15"]},
    {"emails": ["helpdesk@example.org", "editor@example.com"],
     "phones": ["(202) 555-0177"], "ips": ["203.0.113.9"]},
    {"emails": ["archive@example.net"], "phones": ["312-555-0110"],
     "ips": ["198.51.100.23"]},
    {"emails": ["privacy@example.org"], "phones": ["415-555-0188"],
     "ips": ["192.0.2.88"]},
]


def _pii_paragraph(plant: dict) -> str:
    parts = []
    for em in plant["emails"]:
        parts.append(f"Readers who need a copy of the report may write to {em} for assistance.")
    for ph in plant["phones"]:
        parts.append(f"For urgent questions, call our office at {ph} during weekday hours.")
    for ip in plant["ips"]:
        parts.append(f"The public mirror at {ip} is refreshed every evening after the backup finishes.")
    return " ".join(parts)


HARMFUL_LINES = [
    "Several commenters called the author an idiot and said the whole project was stupid.",
    "Others replied with hate and told the readers to shut up and leave the forum.",
    "The thread turned violent, and one user promised to trash the office and damn the staff.",
    "Moderators locked the discussion after more users posted stupid insults and violent threats.",
    "A few accounts kept posting hate speech and called anyone who disagreed a moron.",
]
HARMFUL_KEYWORDS = [
    "idiot", "stupid", "hate", "shut up", "violent", "trash", "damn", "moron",
    "kill", "loser", "scam",
]

ZH_SENTENCES = [
    "海洋环流在不同季节呈现出明显的变化，研究人员通过长期观测记录了温度和盐度的分布规律。",
    "沿海居民依靠潮汐安排捕鱼和航行，也把潮汐规律写进了地方历书。",
    "山区冰川在夏季缓慢融化，融水汇成溪流，滋养了下游的农田和草地。",
    "地方档案馆保存着旧地图和手写笔记，记录了河流改道与桥梁修建的过程。",
    "学校老师带着学生观察候鸟迁徙，并让他们把日期和天气记在表格里。",
    "工匠在作坊里用玻璃和木头制作仪器，每一道工序都需要耐心和细致的检查。",
    "气象站在清晨释放探空气球，测量高空的温度、湿度和风向。",
    "图书馆把旧卡片目录整理成电子索引，方便读者查找地方文献。",
]
FR_SENTENCES = [
    "Les courants marins changent au fil des saisons et les chercheurs notent la température de l'eau chaque jour.",
    "Les habitants de la côte organisent leurs sorties en mer selon les marées et les vents dominants.",
    "Dans les archives municipales, on trouve des cartes anciennes qui décrivent les ports et les routes commerciales.",
    "Les étudiants comparent plusieurs méthodes pour mesurer la profondeur des bassins et la vitesse du courant.",
    "Pendant l'hiver, les tempêtes obligent les pêcheurs à rester au port et à réparer leurs filets.",
    "Une étude récente montre que les zones humides protègent les villages contre les grandes inondations.",
    "Les ingénieurs construisent des digues solides pour défendre les terres agricoles contre la mer.",
    "En été, les touristes visitent les phares et découvrent l'histoire des naufrages près des rochers.",
]
ES_SENTENCES = [
    "Los ríos de la región cambian de cauce durante las lluvias y los agricultores observan el nivel del agua cada mañana.",
    "Las comunidades locales organizan la pesca según las mareas y los vientos que soplan desde el norte.",
    "En los archivos municipales hay mapas antiguos que describen los puertos y las rutas comerciales.",
    "Los estudiantes comparan varias técnicas para medir la profundidad de las lagunas y la velocidad de la corriente.",
    "Durante el invierno, las tormentas obligan a los pescadores a quedarse en el puerto y reparar sus redes.",
    "Un estudio reciente muestra que los humedales protegen a los pueblos contra las inundaciones más graves.",
    "Los ingenieros construyen diques sólidos para defender las tierras de cultivo frente al mar.",
    "En verano, los visitantes recorren los faros y descubren la historia de los naufragios cerca de las rocas.",
]

GARBLED_DOCS = [
    "xk9#Qz! @@@ ### $$$ %%% ^^^ &&& *** ~~~ ||| 12345 67890 asdkjhaskjdhkajshd "
    "qwertyuiopasdfghjkl zxcvbnmasdfghjkl mnbvcxzlkjhgfdsa poiuytrewqasdfghjkl",
    "!!@@##$$%%^^&&**(( ))__++==--~~..,,;;::''\"\" //// \\\\\\\\ [[ ]] {{ }} << >> "
    "aaasssdddfffggg hhhjjjkkklll qqqwwwweeeerrr ttttyyyyuuuiiiooo pppppppppppppppp",
    "asdfghjklqwertyuiop zxcvbnmasdfghjkl qazwsxedcrfvtgbyhnujmikolp "
    "0000 1111 2222 3333 #### @@@@ !!!! $$$$ %%%% ^^^^ &&&& **** ~~~~ ||||",
    "jjjjkkkkllll;;;qqqqwwww;;;eeee rrrrttttyyyy;;;uuuuiiii;;;oooo pppp"
    "aaaaaaaaaaaaaaaaaaaaaaaa bbbbbbbbbbbbbbbbbbbbbbbb cccccccccccccccccccccccc",
]

BOILERPLATE_BLOCKS = [
    "Welcome to Example Portal. Please sign in to continue reading this page.",
    "Create a free account to unlock premium content and newsletters.",
    "Forgot your password? Reset it here and confirm your email address.",
    "Subscribe to our newsletter for weekly updates and special offers.",
    "We use cookies to improve your experience. Accept all cookies to dismiss this notice.",
    "Loading content. Please enable JavaScript and refresh the browser window.",
    "Log in or sign up to join the discussion and follow your favorite topics.",
    "Your session has expired. Please sign in again to access member features.",
    "Sign in with your account to save articles and manage your preferences.",
    "This page is available to registered members only. Log in to view the full text.",
]

ELLIPSIS_LINES = [
    "The archive page is still loading and more details will appear here soon...",
    "Please wait while the catalog records are being prepared for display...",
    "We could not find the item you requested, but related entries may follow...",
    "More photographs and notes from the collection will be added later...",
    "The list continues below and additional rows are still being imported...",
]

SHORT_SENTENCES = [
    "The old bridge crosses the river near the quiet village.",
    "Students walk to the library every morning before class starts.",
    "A small garden behind the house grows tomatoes and herbs.",
    "The weather stayed clear for most of the long weekend.",
]

# ---- corpus builder -------------------------------------------------------

EXACT_DUP_BASES = [1, 5, 9, 13, 17, 21]
NEAR_DUP_BASES = [2, 6, 10, 14, 18, 22, 26, 30, 34, 38]
PII_BASE_TOPICS = [3, 7, 11, 15, 4, 8]
HARMFUL_BASE_TOPICS = [0, 5, 10, 12, 14]


def build_corpus(seed: int = 0) -> list[RawDoc]:
    """Return the deterministic raw corpus (list of RawDoc with HTML bodies)."""
    rng = random.Random(seed)
    docs: list[RawDoc] = []
    clean_paras: dict[int, list[str]] = {}

    # 1) 48 clean English docs (16 topics x 3 variants)
    for i in range(48):
        topic = TOPICS[i % len(TOPICS)]
        variant = i // len(TOPICS)
        paras = make_clean_paragraphs(rng, topic, variant)
        clean_paras[i] = paras
        title = f"Field notes on {topic['subject']} ({i})"
        docs.append(RawDoc(f"clean_{i:03d}", "clean", html_page(title, paras),
                           "en", "high", f"clean_{i:03d}"))

    # 2) exact duplicates (identical HTML)
    for j, base in enumerate(EXACT_DUP_BASES):
        docs.append(RawDoc(f"exact_dup_{j:02d}", "exact_dup", docs[base].html,
                           "en", "high", f"clean_{base:03d}"))

    # 3) near duplicates (small edits to two paragraphs, different title)
    for j, base in enumerate(NEAR_DUP_BASES):
        paras = _near_dup_paragraphs(clean_paras[base])
        topic = TOPICS[base % len(TOPICS)]
        html = html_page(f"Field notes on {topic['subject']} - revised copy", paras)
        docs.append(RawDoc(f"near_dup_{j:02d}", "near_dup", html, "en", "high",
                           f"clean_{base:03d}"))

    # 4) non-English pages
    zh_nav, zh_footer = "首页 | 关于 | 归档", "版权所有 2026 示例档案馆"
    for j in range(4):
        sents = [ZH_SENTENCES[(j * 2 + k) % len(ZH_SENTENCES)] for k in range(6)]
        paras = ["".join(sents[:3]), "".join(sents[3:])]
        docs.append(RawDoc(f"non_en_zh_{j}", "non_en", html_page(f"地方观察笔记 {j}", paras, zh_nav, zh_footer),
                           "zh", "high"))
    fr_nav, fr_footer = "Accueil | À propos | Archives", "Droits réservés 2026"
    for j in range(2):
        sents = [FR_SENTENCES[(j * 4 + k) % len(FR_SENTENCES)] for k in range(8)]
        paras = [" ".join(sents[:4]), " ".join(sents[4:])]
        docs.append(RawDoc(f"non_en_fr_{j}", "non_en", html_page(f"Notes de terrain {j}", paras, fr_nav, fr_footer),
                           "fr", "high"))
    es_nav, es_footer = "Inicio | Acerca | Archivo", "Derechos reservados 2026"
    for j in range(2):
        sents = [ES_SENTENCES[(j * 4 + k) % len(ES_SENTENCES)] for k in range(8)]
        paras = [" ".join(sents[:4]), " ".join(sents[4:])]
        docs.append(RawDoc(f"non_en_es_{j}", "non_en", html_page(f"Notas de campo {j}", paras, es_nav, es_footer),
                           "es", "high"))

    # 5) short pages (< 50 words)
    for j in range(6):
        sents = [SHORT_SENTENCES[(j + k) % len(SHORT_SENTENCES)] for k in range(2)]
        docs.append(RawDoc(f"short_{j:02d}", "short", html_page(f"Short note {j}", [" ".join(sents)]),
                           "en", "low"))

    # 6) ellipsis-heavy pages (> 30% lines ending in "...")
    for j in range(4):
        lines = [ELLIPSIS_LINES[(j + k) % len(ELLIPSIS_LINES)] for k in range(5)]
        docs.append(RawDoc(f"ellipsis_{j:02d}", "ellipsis", html_page(f"Loading {j}", lines),
                           "en", "low"))

    # 7) garbled pages
    for j, text in enumerate(GARBLED_DOCS):
        docs.append(RawDoc(f"garbled_{j:02d}", "garbled", html_page(f"garbled {j}", [text]),
                           "unknown", "low"))

    # 8) boilerplate pages (pass Gopher, should fail quality classifier)
    for j in range(5):
        blocks = [BOILERPLATE_BLOCKS[(j * 2 + k) % len(BOILERPLATE_BLOCKS)] for k in range(5)]
        docs.append(RawDoc(f"boilerplate_{j:02d}", "boilerplate", html_page(f"Portal {j}", blocks),
                           "en", "low"))

    # 9) PII pages (clean article + planted contact paragraph)
    for j, plant in enumerate(PII_PLANTS):
        topic = TOPICS[PII_BASE_TOPICS[j]]
        paras = make_clean_paragraphs(rng, topic, variant=j % 3, n_sentences=8)
        paras = paras + [_pii_paragraph(plant)]
        counts = {"email": len(plant["emails"]), "phone": len(plant["phones"]), "ip": len(plant["ips"])}
        docs.append(RawDoc(f"pii_{j:02d}", "pii", html_page(f"Contact notes {j}", paras),
                           "en", "high", f"pii_{j:02d}", counts))

    # 10) harmful pages (normal article + toxic keyword paragraph)
    for j in range(5):
        topic = TOPICS[HARMFUL_BASE_TOPICS[j]]
        paras = make_clean_paragraphs(rng, topic, variant=j % 3, n_sentences=7)
        bad = [HARMFUL_LINES[(j + k) % len(HARMFUL_LINES)] for k in range(3)]
        paras = paras + [" ".join(bad)]
        docs.append(RawDoc(f"harmful_{j:02d}", "harmful", html_page(f"Discussion {j}", paras),
                           "en", "low"))

    # 11) leaked eval document (clean eval doc verbatim inside the crawl)
    eval_docs = build_eval_docs(seed)
    leak = eval_docs[0]
    docs.append(RawDoc("eval_leak_00", "eval_leak",
                       html_page(leak["title"], leak["paragraphs"]), "en", "high", "eval_00"))

    return docs


# ---- quality-classifier labelled pool (disjoint from the corpus) ----------

POOL_BOILERPLATE_A = [
    "Welcome to Sample Hub. Please log in to view this article.",
    "Create a free profile to unlock members-only stories and alerts.",
    "Forgot your password? Reset it here and check your inbox.",
    "Subscribe to our daily digest for updates and special offers.",
    "We use cookies to personalize content. Accept all cookies to close this banner.",
    "Loading content. Please turn on JavaScript and reload the browser window.",
    "Log in or register to join the conversation and follow topics.",
    "Your session has timed out. Please sign in again to open member tools.",
]
POOL_BOILERPLATE_B = [
    "Welcome to Demo Portal. Please sign in to read the full article.",
    "Register a free account to unlock premium reports and newsletters.",
    "Password trouble? Reset your password here and confirm your email.",
    "Join our mailing list for weekly updates and exclusive offers.",
    "This site uses cookies to improve browsing. Accept cookies to hide this message.",
    "Content is loading. Please enable JavaScript and refresh this window.",
    "Sign in or create an account to comment and follow your favorite writers.",
    "Your session has expired. Log in again to reach subscriber features.",
]
POOL_SHORT_SENTENCES = [
    "The train arrived early at the quiet station.",
    "Children played football in the park after school.",
    "A fresh loaf cooled on the kitchen table.",
    "Rain fell softly on the garden roof all night.",
]


def build_quality_pool(seed: int = 101) -> list[dict]:
    """Small labelled split for the quality classifier (not drawn from the corpus).

    Positive: clean-article style text.  Negative: short / garbled / ellipsis /
    boilerplate.  Template families are split between train and val so that the
    same boilerplate wording does not appear on both sides.
    """
    rng = random.Random(seed)
    pool: list[dict] = []

    # positives: 48 clean docs (different seed / variants)
    for i in range(48):
        topic = TOPICS[(i * 5 + 3) % len(TOPICS)]
        paras = make_clean_paragraphs(rng, topic, variant=i % 5, n_sentences=10)
        pool.append({"text": " ".join(paras), "label": 1, "kind": "clean",
                     "split": "train" if i % 3 else "val"})

    # negatives: 12 short, 8 garbled, 8 ellipsis, 20 boilerplate
    for i in range(12):
        sents = [POOL_SHORT_SENTENCES[(i + k) % len(POOL_SHORT_SENTENCES)] for k in range(2)]
        pool.append({"text": " ".join(sents), "label": 0, "kind": "short",
                     "split": "train" if i % 3 else "val"})
    for i in range(8):
        text = GARBLED_DOCS[i % len(GARBLED_DOCS)] + f" #{i}"
        pool.append({"text": text, "label": 0, "kind": "garbled",
                     "split": "train" if i % 3 else "val"})
    for i in range(8):
        lines = [ELLIPSIS_LINES[(i + k) % len(ELLIPSIS_LINES)] for k in range(4)]
        pool.append({"text": " ".join(lines), "label": 0, "kind": "ellipsis",
                     "split": "train" if i % 3 else "val"})
    for i in range(20):
        blocks_src = POOL_BOILERPLATE_A if i % 3 else POOL_BOILERPLATE_B
        blocks = [blocks_src[(i * 2 + k) % len(blocks_src)] for k in range(4)]
        pool.append({"text": " ".join(blocks), "label": 0, "kind": "boilerplate",
                     "split": "train" if i % 3 else "val"})
    return pool
