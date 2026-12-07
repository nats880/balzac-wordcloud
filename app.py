"""Balzac Word Clouds: word clouds and vocabulary study for Honoré de Balzac's
novels, in the original French or in English translation (texts from Project
Gutenberg). Built for literature students who are learning French."""

import csv
import html
import io
import json
import os
import re
import tempfile
import time
import unicodedata
from urllib.parse import quote

import numpy as np
import pandas as pd
import requests
import streamlit as st
import streamlit.components.v1 as components
from PIL import Image
from wordcloud import STOPWORDS, WordCloud

st.set_page_config(page_title="Balzac Word Clouds", layout="wide")

# ---------------------------------------------------------------------------
# The novels
# ---------------------------------------------------------------------------
# Most of Balzac's French originals are on Project Gutenberg only inside the
# 18 volumes of "La Comédie humaine" (Furne edition). For those, fr_id is the
# volume and start/end are the headings that open the novel and the next text,
# so the app can cut the novel out of its volume. A work with start=None is a
# book of its own on Gutenberg. en_id is the English translation.
WORKS = [
    dict(fr="Le Père Goriot", en="Father Goriot", year="1835",
         fr_id=55860, vol=9, start="LE PÈRE GORIOT", end="FIN DU NEUVIÈME VOLUME", en_id=1237),
    dict(fr="Eugénie Grandet", en="Eugénie Grandet", year="1833",
         fr_id=11049, vol=None, start=None, end=None, en_id=1715),
    dict(fr="La Peau de chagrin", en="The Magic Skin", year="1831",
         fr_id=71773, vol=14, start="LA PEAU DE CHAGRIN", end="JÉSUS-CHRIST EN FLANDRE", en_id=1307),
    dict(fr="Illusions perdues", en="Lost Illusions", year="1837–1843",
         fr_id=54723, vol=8, start="ILLUSIONS PERDUES", end="FIN DU HUITIÈME VOLUME", en_id=13159),
    dict(fr="Le Colonel Chabert", en="Colonel Chabert", year="1832",
         fr_id=58244, vol=10, start="LE COLONEL CHABERT", end="FACINO CANE", en_id=1954),
    dict(fr="César Birotteau", en="The Rise and Fall of César Birotteau", year="1837",
         fr_id=58244, vol=10, start="CÉSAR BIROTTEAU", end="FIN DU DIXIÈME VOLUME", en_id=1942),
    dict(fr="Sarrasine", en="Sarrasine", year="1830",
         fr_id=58244, vol=10, start="SARRASINE", end="L'INTERDICTION", en_id=1826),
    dict(fr="La Cousine Bette", en="Cousin Betty", year="1846",
         fr_id=74126, vol=17, start="LA COUSINE BETTE", end="DEUXIÈME ÉPISODE", en_id=1749),
    dict(fr="Le Cousin Pons", en="Cousin Pons", year="1847",
         fr_id=74126, vol=17, start="LE COUSIN PONS", end="TABLE DES MATIÈRES", en_id=1856),
    dict(fr="Le Lys dans la vallée", en="The Lily of the Valley", year="1836",
         fr_id=52831, vol=7, start="LE LYS DANS LA VALLÉE", end="FIN DU TOME SEPTIÈME", en_id=1569),
    dict(fr="Les Chouans", en="The Chouans", year="1829",
         fr_id=71022, vol=13, start="LES CHOUANS", end="FIN DU CINQUIÈME LIVRE", en_id=1921),
    dict(fr="Le Médecin de campagne", en="The Country Doctor", year="1833",
         fr_id=71022, vol=13, start="LE MÉDECIN DE CAMPAGNE", end="LE CURÉ DE VILLAGE", en_id=1350),
    dict(fr="Le Chef-d'œuvre inconnu", en="The Hidden Masterpiece", year="1831",
         fr_id=71773, vol=14, start="LE CHEF-D'ŒUVRE INCONNU", end="LA RECHERCHE DE L'ABSOLU", en_id=1553),
    dict(fr="La Recherche de l'Absolu", en="The Alkahest", year="1834",
         fr_id=71773, vol=14, start="LA RECHERCHE DE L'ABSOLU", end="FIN DU TOME QUATORZIÈME", en_id=1453),
    dict(fr="Ursule Mirouët", en="Ursula", year="1841",
         fr_id=49482, vol=5, start="URSULE MIROUËT", end="EUGÉNIE GRANDET", en_id=1223),
    dict(fr="Gobseck", en="Gobseck", year="1830",
         fr_id=43851, vol=2, start="GOBSECK", end="AUTRE ÉTUDE DE FEMME", en_id=1389),
    dict(fr="La Duchesse de Langeais", en="The Duchesse of Langeais", year="1834",
         fr_id=55860, vol=9, start="LA DUCHESSE DE LANGEAIS", end="LA FILLE AUX YEUX D'OR", en_id=469),
    dict(fr="La Femme de trente ans", en="A Woman of Thirty", year="1842",
         fr_id=45060, vol=3, start="LA FEMME DE TRENTE ANS", end="LE CONTRAT DE MARIAGE", en_id=1950),
    dict(fr="La Maison du Chat-qui-pelote", en="At the Sign of the Cat and Racket", year="1830",
         fr_id=24217, vol=None, start=None, end=None, en_id=1680),
]

# French function words, auxiliary verb forms and other very common words.
# Checked against both the word as written and its dictionary form.
FRENCH_STOPWORDS = set("""
a à ai aie aient aies ait alors as au aucun aucune aujourd aujourd'hui auquel aura aurai
auraient aurais aurait auras aurez auriez aurions aurons auront aussi autre autres aux
auxquelles auxquels avaient avais avait avant avec avez aviez avions avoir avons ayant ayez
ayons bien c ça car ce ceci cela celle celles celui cependant certes ces cet cette ceux chacun
chacune chaque chez comme comment d dans de depuis des dès devait devant doit donc dont du
duquel elle elles en encore entre es est et étaient étais était étant été êtes étiez étions
être eu eue eues eurent eus eusse eussent eut eût eux faire fait faut fallait fois furent fus
fut fût hui ici il ils j jamais je jusqu jusque l la là laquelle le lequel les lesquelles
lesquels leur leurs lors lorsqu lorsque lui m ma mais me même mêmes mes mlle mme moi moins mon
n ne ni non nos notre nous ô on ont ou où par parce pas pendant peu peut peuvent plus plusieurs
point pour pourquoi pouvait pouvez pouvoir pouvons puis puisqu puisque qu quand que quel quelle
quelles quelque quelques quels qui quoi quoiqu quoique s sa sans se selon sera serai seraient
serais serait seras serez seriez serions serons seront ses si sien sienne soi soient sois soit
sommes son sont sous soyez soyons suis sur t ta tandis tant te tel telle telles tels tes toi ton
toujours tous tout toute toutes très trop tu un une va vais vers voici voilà vont vos votre
vôtre vous vu y
""".split())

ENGLISH_STOPWORDS = {w.lower() for w in STOPWORDS} | {"be", "have", "do", "upon"}

STOPWORDS_BY_LANG = {"fr": FRENCH_STOPWORDS, "en": ENGLISH_STOPWORDS}

# Groups of words that word cloud makers usually leave out: frequent words that
# say little about a story. Each: (label, examples in both languages, ticked at
# the start, French dictionary forms, English dictionary forms).
LEAVE_OUT = {
    "address": ("Forms of address", "monsieur, madame · Mr, Mrs", True,
                "monsieur madame mademoiselle messieurs mesdames mesdemoiselles monseigneur sieur",
                "mr mrs miss sir madam madame monsieur mademoiselle mme mlle"),
    "speech": ("Speech verbs", "dire, répondre · say, reply", True,
               "dire répondre demander écrier reprendre ajouter crier répliquer murmurer exclamer",
               "say reply ask cry exclaim answer add rejoin murmur tell"),
    "verbs": ("Very common verbs", "faire, aller · make, go", False,
              "être avoir faire aller venir pouvoir vouloir savoir voir devoir prendre donner "
              "mettre falloir trouver croire",
              "be have do make go come can will know see take give get let seem think"),
    "vague": ("Vague words", "chose, fois · thing, time", False,
              "chose fois sorte manière façon moment rien",
              "thing time way kind sort moment nothing something anything"),
    "numbers": ("Numbers", "deux, cent · two, hundred", False,
                "un deux trois quatre cinq six sept huit neuf dix onze douze quinze vingt trente "
                "quarante cinquante soixante cent mille million premier second deuxième troisième",
                "one two three four five six seven eight nine ten eleven twelve fifteen twenty "
                "thirty forty fifty sixty hundred thousand million first second third"),
    "nobility": ("Titles of nobility", "comte, baron · count, baron", False,
                 "comte comtesse baron baronne marquis marquise duc duchesse vicomte vicomtesse "
                 "prince princesse chevalier",
                 "count countess baron baroness marquis marquise duke duchess viscount "
                 "viscountess prince princess chevalier"),
}

# Fonts chosen for readability. All four have every French accented letter.
CDN = "https://cdn.jsdelivr.net/gh/"
FONTS = {
    "Atkinson Hyperlegible": dict(
        about="Made by the Braille Institute for readers with low vision: letters that "
              "look alike elsewhere (I, l, 1 or O, 0) have clearly different shapes.",
        regular=CDN + "google/fonts@main/ofl/atkinsonhyperlegible/AtkinsonHyperlegible-Regular.ttf",
        bold=CDN + "google/fonts@main/ofl/atkinsonhyperlegible/AtkinsonHyperlegible-Bold.ttf"),
    "Lexend": dict(
        about="Wide letters with generous spacing, designed to make reading less tiring.",
        regular=CDN + "google/fonts@main/ofl/lexend/Lexend%5Bwght%5D.ttf",   # all weights in one
        bold=CDN + "googlefonts/lexend@main/fonts/lexend/ttf/Lexend-Bold.ttf"),
    "OpenDyslexic": dict(
        about="Letters weighted at the bottom, which some readers with dyslexia find easier.",
        regular=CDN + "antijingoist/opendyslexic@master/compiled/OpenDyslexic-Regular.otf",
        bold=CDN + "antijingoist/opendyslexic@master/compiled/OpenDyslexic-Bold.otf"),
    "Source Sans": dict(
        about="Streamlit's standard font: plain and compact.",
        regular=CDN + "adobe-fonts/source-sans@release/TTF/SourceSans3-Regular.ttf",
        bold=CDN + "adobe-fonts/source-sans@release/TTF/SourceSans3-Bold.ttf"),
}
LANG_NAME = {"fr": "French original", "en": "English translation"}

CONTENT_POS = ["NOUN", "PROPN", "VERB", "ADJ", "ADV"]
POS_NAME = {"NOUN": "noun", "PROPN": "name", "VERB": "verb", "ADJ": "adjective", "ADV": "adverb"}
WORD_TYPES = {
    "All content words": ["NOUN", "PROPN", "VERB", "ADJ", "ADV"],
    "Nouns": ["NOUN"],
    "Adjectives": ["ADJ"],
    "Verbs": ["VERB"],
    "Adverbs": ["ADV"],
    "Names only (characters and places)": ["PROPN"],
}
COUNT_MODES = ["Dictionary form (lemma)", "Exact word form"]
LANG_CHOICES = {"French (original)": ["fr"], "English (translation)": ["en"],
                "Both, side by side": ["fr", "en"]}
# Colour schemes: the plotting library's name (kept in share links) and a plain name.
COLORMAP_NAMES = {
    "viridis": "Purple, green and yellow",
    "plasma": "Blue, pink and yellow",
    "inferno": "Black, red and yellow",
    "magma": "Black, pink and cream",
    "cividis": "Blue and yellow",
    "Dark2": "Mixed dark colours",
    "tab10": "Mixed bright colours",
    "copper": "Black to copper",
}
COLORMAPS = list(COLORMAP_NAMES)
BACKGROUND_NAMES = {"white": "White", "black": "Black", "lightyellow": "Cream",
                    "lightgrey": "Light grey"}
BACKGROUNDS = list(BACKGROUND_NAMES)
SHAPES = ["Rectangle", "Circle", "Heart"]

ILLUSTRATION = re.compile(r"\[Illustration[^\]]*\]")
# Wikimedia asks every app to name itself and give a contact address.
USER_AGENT = {"User-Agent": "BalzacWordClouds/1.1 (https://balzac-wordcloud.streamlit.app; educational app)"}


# ---------------------------------------------------------------------------
# Getting the text
# ---------------------------------------------------------------------------
@st.cache_data(show_spinner=False, max_entries=40)
def fetch_gutenberg(book_id):
    urls = [
        f"https://www.gutenberg.org/cache/epub/{book_id}/pg{book_id}.txt",
        f"https://gutenberg.pglaf.org/cache/epub/{book_id}/pg{book_id}.txt",
        f"https://www.gutenberg.org/files/{book_id}/{book_id}-0.txt",
    ]
    for u in urls:
        try:
            r = requests.get(u, timeout=60, headers=USER_AGENT)
        except requests.RequestException:
            continue
        if r.status_code == 200:
            r.encoding = "utf-8"
            if "PROJECT GUTENBERG" in r.text.upper():
                return r.text
    raise ConnectionError(f"Could not download Project Gutenberg book {book_id}")


def strip_boilerplate(text):
    start = re.search(r"\*\*\* ?START OF (THE|THIS) PROJECT GUTENBERG EBOOK.*?\*\*\*", text, re.S)
    if start:
        text = text[start.end():]
    end = re.search(r"\*\*\* ?END OF (THE|THIS) PROJECT GUTENBERG EBOOK", text)
    if end:
        text = text[:end.start()]
    return text


def heading(title):
    """A line holding only this heading (optional full stop); ' matches ' or ’."""
    body = re.escape(title).replace("'", "['’]")
    return re.compile(r"^[ \t]*" + body + r"\.?[ \t]*$", re.M)


def extract_work(text, start, end):
    """Cut one novel out of a Comédie humaine volume."""
    starts = [m.end() for m in heading(start).finditer(text)]
    ends = [m.start() for m in heading(end).finditer(text)]
    # The title also appears on the volume's title page, so take the last
    # opening heading that still has a closing heading after it.
    for s in reversed(starts):
        later = [e for e in ends if e > s]
        if later:
            return text[s:min(later)]
    raise ValueError(f"Could not find '{start}' in the volume")


@st.cache_data(show_spinner=False, max_entries=40)
def get_text(work_index, lang):
    work = WORKS[work_index]
    if lang == "fr":
        raw = fetch_gutenberg(work["fr_id"]).replace("\r", "")
        raw = ILLUSTRATION.sub(" ", raw)
        if work["start"]:
            text = extract_work(raw, work["start"], work["end"])
        else:
            text = strip_boilerplate(raw)
    else:
        raw = fetch_gutenberg(work["en_id"]).replace("\r", "")
        text = ILLUSTRATION.sub(" ", strip_boilerplate(raw))
        # The English editions end with an index of characters: leave it out.
        text = re.split(r"\n\s*ADDENDUM\s*\n", text)[0]
    # Gutenberg marks italics with underscores.
    return text.replace("_", "").replace("’", "'")


# ---------------------------------------------------------------------------
# Language analysis (spaCy): dictionary forms, word types, gender, sentences
# ---------------------------------------------------------------------------
# Words that show a French noun's gender when they come right before it. (mon, ton
# and son are left out: they also go before feminine words starting with a vowel.)
MASC_ARTICLES = {"le", "un", "ce", "cet", "du", "au"}
FEM_ARTICLES = {"la", "une", "cette", "ma", "ta", "sa"}

# spaCy's French dictionary treats madame as a form of monsieur: keep them apart.
LEMMA_FIXES = {"madame": "madame", "mesdames": "madame",
               "mademoiselle": "mademoiselle", "mesdemoiselles": "mademoiselle"}


@st.cache_resource(show_spinner=False)
def load_nlp(lang):
    import spacy
    name = "fr_core_news_sm" if lang == "fr" else "en_core_web_sm"
    nlp = spacy.load(name, exclude=["parser", "ner"])
    nlp.add_pipe("sentencizer")
    return nlp


@st.cache_data(show_spinner=False, max_entries=12)
def analyse(work_index, lang):
    """One row per word in the novel, plus the list of its sentences."""
    nlp = load_nlp(lang)
    paragraphs = [" ".join(p.split()) for p in re.split(r"\n\s*\n", get_text(work_index, lang))]
    paragraphs = [p for p in paragraphs if p]

    rows, sentences = [], []
    for doc in nlp.pipe(paragraphs, batch_size=128):
        for sent in doc.sents:
            sid = len(sentences)
            sentences.append(sent.text)
            first = True
            for tok in sent:
                if not tok.is_alpha:
                    continue
                lemma = tok.text if tok.pos_ == "PROPN" else tok.lemma_.lower()
                lemma = LEMMA_FIXES.get(tok.lower_, lemma)
                gender = tok.morph.get("Gender")
                prev = doc[tok.i - 1].lower_ if tok.i > 0 else ""
                article = "Masc" if prev in MASC_ARTICLES else "Fem" if prev in FEM_ARTICLES else ""
                rows.append((tok.text, tok.text.lower(), lemma or tok.text.lower(),
                             tok.pos_, gender[0] if gender else "", article, sid, first))
                first = False
    df = pd.DataFrame(rows, columns=["form", "lower", "lemma", "pos", "gender", "article",
                                     "sent", "initial"])

    # spaCy misses some names (Eugène, Vautrin) and lowercases them like ordinary
    # words. A word written with a capital nearly every time it is not the first
    # word of a sentence is treated as a name.
    capital = df["form"].str[:1].str.isupper()
    inside = ~df["initial"]
    stats = (pd.DataFrame({"lower": df["lower"], "cap": capital & inside, "inside": inside})
             .groupby("lower").sum())
    names = stats.index[(stats["inside"] >= 3) & (stats["cap"] >= 0.8 * stats["inside"])]
    is_name = df["lower"].isin(names)
    usual = (df[is_name & capital].groupby("lower")["form"]
             .agg(lambda s: s.value_counts().index[0]))
    df.loc[is_name, "pos"] = "PROPN"
    df.loc[is_name, "lemma"] = df.loc[is_name, "lower"].map(usual).fillna(df.loc[is_name, "form"])

    df = df.drop(columns="initial")
    for c in ["form", "lower", "lemma", "pos", "gender", "article"]:
        df[c] = df[c].astype("category")
    return df, sentences


def content_words(df, lang, pos_list, extra=()):
    """Rows for content words of the chosen types, without common or excluded words."""
    stop = STOPWORDS_BY_LANG[lang] | set(extra)
    keep = (df["pos"].isin(pos_list)
            & ~df["lower"].isin(stop) & ~df["lemma"].str.lower().isin(stop)
            & (df["lower"].str.len() > 1))
    return df[keep]


@st.cache_data(show_spinner=False, max_entries=120)
def word_counts(work_index, lang, count_mode, pos_list, extra):
    """DataFrame: key, display, count, sorted by count."""
    df, _ = analyse(work_index, lang)
    words = content_words(df, lang, list(pos_list), extra)
    if count_mode == COUNT_MODES[0]:
        counts = words.groupby("lemma", observed=True).size().rename("count").reset_index()
        counts["key"] = counts["lemma"].astype(str)
        counts["display"] = counts["key"]
    else:
        counts = words.groupby("lower", observed=True).size().rename("count").reset_index()
        counts["key"] = counts["lower"].astype(str)
        forms = (words.groupby(["lower", "form"], observed=True).size().rename("n").reset_index()
                 .sort_values("n", ascending=False).drop_duplicates("lower"))
        counts = counts.merge(forms[["lower", "form"]], on="lower", how="left")
        counts["display"] = counts["form"].astype(str)
    counts = counts[counts["count"] > 0].sort_values("count", ascending=False)
    return counts[["key", "display", "count"]].reset_index(drop=True), len(df)


# ---------------------------------------------------------------------------
# Drawing the cloud
# ---------------------------------------------------------------------------
def shape_mask(shape, upload):
    """A numpy mask: 255 where no words go, 0 where words go. None = rectangle."""
    if upload is not None:
        img = Image.open(io.BytesIO(upload))
        if img.mode in ("RGBA", "LA", "P"):
            img = img.convert("RGBA")
            white = Image.new("RGBA", img.size, "white")
            img = Image.alpha_composite(white, img)
        img = img.convert("L")
        scale = 1000 / max(img.size)
        img = img.resize((max(1, int(img.width * scale)), max(1, int(img.height * scale))))
        mask = np.where(np.array(img) < 128, 0, 255).astype(np.uint8)
        if (mask == 0).sum() < 2000:
            return "empty"
        return mask

    n = 900
    yy, xx = np.mgrid[0:n, 0:n]
    if shape == "Circle":
        outside = (xx - n / 2) ** 2 + (yy - n / 2) ** 2 > (n * 0.48) ** 2
    elif shape == "Heart":
        x = (xx - n / 2) / (n / 3.2)
        y = -(yy - n * 0.46) / (n / 3.2)
        outside = (x ** 2 + y ** 2 - 1) ** 3 - x ** 2 * y ** 3 > 0
    else:
        return None
    return np.where(outside, 255, 0).astype(np.uint8)


@st.cache_resource(show_spinner=False)
def font_file(name):
    """Download a font's bold file once and return its path. Raises on failure,
    so a failed download is tried again next time."""
    url = FONTS[name]["bold"]
    r = requests.get(url, timeout=30, headers=USER_AGENT)
    r.raise_for_status()
    path = os.path.join(tempfile.gettempdir(), "balzac_" + url.rsplit("/", 1)[-1])
    with open(path, "wb") as f:
        f.write(r.content)
    return path


def font_css(name):
    """CSS that sets the whole page in the chosen font (icons keep their own font)."""
    font = FONTS[name]
    if "%5Bwght%5D" in font["regular"]:   # one variable file holds every weight
        faces = (f"@font-face {{ font-family: 'Reading font'; src: url('{font['regular']}'); "
                 "font-weight: 100 900; font-display: swap; }")
    else:
        faces = "\n".join(
            f"@font-face {{ font-family: 'Reading font'; src: url('{font[w]}'); "
            f"font-weight: {weight}; font-display: swap; }}"
            for w, weight in (("regular", 400), ("bold", 700)))
    return f"""<style>
{faces}
.stApp, body *:not([data-testid="stIconMaterial"]):not(code) {{
    font-family: 'Reading font', 'Source Sans', sans-serif !important;
}}
</style>"""


@st.cache_data(show_spinner=False, max_entries=80)
def build_cloud(work_index, lang, count_mode, pos_list, extra,
                max_words, colormap, background, shape, upload, font):
    counts, _ = word_counts(work_index, lang, count_mode, pos_list, extra)
    top = counts.head(max_words)
    freqs = dict(zip(top["display"], top["count"]))
    if not freqs:
        return None
    mask = shape_mask(shape, upload)
    if isinstance(mask, str):
        mask = None
    try:
        font_path = font_file(font)
    except requests.RequestException:
        font_path = None   # the word cloud library's own font
    wc = WordCloud(width=1200, height=700, background_color=background, font_path=font_path,
                   colormap=colormap, max_words=max_words, mask=mask,
                   random_state=42, prefer_horizontal=0.9)
    wc.generate_from_frequencies(freqs)
    buf = io.BytesIO()
    wc.to_image().save(buf, format="PNG")
    return buf.getvalue()


# ---------------------------------------------------------------------------
# Dictionary: English meanings from Wiktionary
# ---------------------------------------------------------------------------
WIKT_POS = {"NOUN": "Noun", "VERB": "Verb", "ADJ": "Adjective", "ADV": "Adverb",
            "PROPN": "Proper noun"}
TAG = re.compile(r"<[^>]+>")
# Wiktionary sometimes embeds page styling (<style>...</style>) inside a definition.
STYLE = re.compile(r"<style\b.*?</style>", re.S | re.I)


@st.cache_resource(show_spinner=False)
def meaning_store():
    """Meanings shared by every visitor: {word: [(part of speech, [definitions])]}."""
    return {}


@st.cache_resource(show_spinner=False)
def wiktionary_session():
    session = requests.Session()
    session.headers.update(USER_AGENT)
    return session


def lookup_meanings(word):
    """French entries for a word on English Wiktionary. Network errors are not stored.

    Wikimedia refuses bursts of requests (status 429), so words are looked up one
    at a time, waiting when asked to."""
    store = meaning_store()
    if word in store:
        return store[word]
    url = "https://en.wiktionary.org/api/rest_v1/page/definition/" + quote(word, safe="")
    for attempt in range(3):
        try:
            r = wiktionary_session().get(url, timeout=10)
        except requests.RequestException:
            return None
        if r.status_code != 429:
            break
        try:
            wait = float(r.headers.get("retry-after", 2))
        except ValueError:
            wait = 2
        time.sleep(min(wait, 10))
    if r.status_code == 404:
        store[word] = []
        return []
    if r.status_code != 200:
        return None
    entries = []
    for entry in r.json().get("fr", []):
        defs = []
        for d in entry.get("definitions", []):
            text = html.unescape(TAG.sub("", STYLE.sub("", d.get("definition", ""))))
            text = re.sub(r"\.mw-parser-output[^{}]*\{[^{}]*\}", "", text).strip()
            if text:
                defs.append(" ".join(text.split()))
        if defs:
            entries.append((entry.get("partOfSpeech", ""), defs[:4]))
    store[word] = entries
    return entries


def lookup_many(words):
    """Look up several words one by one, with a progress bar for new ones."""
    store = meaning_store()
    new = [w for w in words if w not in store]
    bar = st.progress(0.0, "Looking up English meanings (only the first time)...") if new else None
    result = {}
    for w in words:
        result[w] = lookup_meanings(w)
        if bar and w in new:
            done = new.index(w) + 1
            bar.progress(done / len(new), f"Looking up English meanings (only the first time): "
                                          f"{done} of {len(new)}")
    if bar:
        bar.empty()
    return result


def short_meaning(entries, pos):
    """The first definition, preferring the entry for this part of speech."""
    if not entries:
        return ""
    wanted = WIKT_POS.get(pos)
    for entry_pos, defs in entries:
        if entry_pos == wanted:
            return defs[0]
    return entries[0][1][0]


# ---------------------------------------------------------------------------
# Word details
# ---------------------------------------------------------------------------
@st.cache_data(show_spinner=False, max_entries=12)
def lemma_table(work_index):
    """French content words by dictionary form: part of speech, gender, count, rank."""
    df, _ = analyse(work_index, "fr")
    words = content_words(df, "fr", CONTENT_POS)
    table = (words.groupby("lemma", observed=True)
             .agg(count=("form", "size"),
                  pos=("pos", lambda s: s.value_counts().index[0]),
                  gender=("gender", lambda s: s[s != ""].value_counts().index[0]
                          if (s != "").any() else ""))
             .reset_index())
    table["lemma"] = table["lemma"].astype(str)
    table["pos"] = table["pos"].astype(str)
    table["gender"] = table["gender"].astype(str)

    # spaCy guesses gender word by word and sometimes gets it wrong (it can call
    # monsieur feminine). The articles in front of a noun across the whole novel
    # are a better guide: use them when there are enough and they agree.
    cues = (words[words["article"] != ""].groupby(["lemma", "article"], observed=True)
            .size().unstack(fill_value=0))
    cues.columns = cues.columns.astype(str)
    for g in ("Masc", "Fem"):
        if g not in cues:
            cues[g] = 0
    cues.index = cues.index.astype(str)
    total = cues["Masc"] + cues["Fem"]
    by_article = pd.Series("", index=cues.index)
    by_article[(total >= 2) & (cues["Masc"] >= 0.7 * total)] = "Masc"
    by_article[(total >= 2) & (cues["Fem"] >= 0.7 * total)] = "Fem"
    from_articles = table["lemma"].map(by_article).fillna("")
    table["gender"] = from_articles.where(from_articles != "", table["gender"])
    table = table[table["count"] > 0].sort_values("count", ascending=False).reset_index(drop=True)
    table["rank"] = range(1, len(table) + 1)
    return table


TITLES = {"monsieur", "madame", "mademoiselle", "monseigneur"}


def with_article(lemma, pos, gender):
    """'la femme', 'le temps', "l'or (m.)" for nouns; the word alone otherwise."""
    if pos != "NOUN" or gender not in ("Masc", "Fem"):
        return lemma
    abbr = "(m.)" if gender == "Masc" else "(f.)"
    if lemma in TITLES:   # used as titles, without an article: "madame Vauquer"
        return f"{lemma} {abbr}"
    first = lemma[0].lower()
    if first in "aâàeéèêëiîïoôœuûùy":
        return f"l'{lemma} {abbr}"
    if first == "h":   # l'homme but la haine: the article depends on the word
        return f"{lemma} {abbr}"
    return ("le " if gender == "Masc" else "la ") + lemma


def gender_name(pos, gender):
    # Only nouns have a fixed gender; adjectives agree with the noun they describe.
    if pos != "NOUN" or not gender:
        return ""
    return {"Masc": "masculine", "Fem": "feminine"}.get(gender, "")


def example_sentence(df, sentences, lemma):
    """A sentence of moderate length using the word, for flashcards."""
    sids = df.loc[df["lemma"] == lemma, "sent"].unique()
    best = None
    for sid in sids:
        n = len(sentences[sid].split())
        if 6 <= n <= 30:
            return sentences[sid]
        if best is None or abs(n - 15) < abs(len(sentences[best].split()) - 15):
            best = sid
    return sentences[best] if best is not None else ""


def speak_button(text, label="Listen"):
    """Read French text aloud with the browser's own French voice."""
    components.html(f"""
        <button id="b" style="font: 14px sans-serif; padding: 6px 14px; border-radius: 8px;
            border: 1px solid #bbb; background: #fff; cursor: pointer;">&#128264; {html.escape(label)}</button>
        <span id="m" style="font: 12px sans-serif; color: #888; margin-left: 8px;"></span>
        <script>
        document.getElementById("b").onclick = () => {{
            if (!("speechSynthesis" in window)) {{
                document.getElementById("m").textContent = "Your browser cannot read text aloud.";
                return;
            }}
            const u = new SpeechSynthesisUtterance({json.dumps(text)});
            u.lang = "fr-FR"; u.rate = 0.85;
            const fr = speechSynthesis.getVoices().find(v => v.lang && v.lang.startsWith("fr"));
            if (fr) u.voice = fr;
            speechSynthesis.cancel(); speechSynthesis.speak(u);
        }};
        </script>""", height=44)


def highlight(sentence, forms):
    """Escape Markdown and bold every form of the word."""
    text = re.sub(r"([\\`*_{}\[\]<>#|~$])", r"\\\1", sentence)
    pattern = r"(?<![\w])(" + "|".join(re.escape(f) for f in sorted(forms, key=len, reverse=True)) + r")(?![\w])"
    return re.sub(pattern, r"**\1**", text)


def slug(text):
    """'Le Père Goriot' -> 'le_pere_goriot'."""
    text = unicodedata.normalize("NFKD", text.replace("œ", "oe").replace("Œ", "OE"))
    text = text.encode("ascii", "ignore").decode()
    return re.sub(r"[^a-z0-9]+", "_", text.lower()).strip("_")


def to_csv(rows, header, bom=False):
    buf = io.StringIO()
    writer = csv.writer(buf)
    if header:
        writer.writerow(header)
    writer.writerows(rows)
    data = buf.getvalue().encode("utf-8")
    return (b"\xef\xbb\xbf" + data) if bom else data


# ---------------------------------------------------------------------------
# Settings from the page address (shareable links)
# ---------------------------------------------------------------------------
NOVEL_SLUGS = [slug(w["fr"]) for w in WORKS]
LANG_CODES = {"fr": "French (original)", "en": "English (translation)", "both": "Both, side by side"}
TYPE_CODES = dict(zip(["all", "nouns", "adjectives", "verbs", "adverbs", "names"], WORD_TYPES))
COUNT_CODES = {"lemma": COUNT_MODES[0], "form": COUNT_MODES[1]}


def code_of(mapping, value):
    return next(k for k, v in mapping.items() if v == value)


if "settings_loaded" not in st.session_state:
    q = st.query_params
    defaults = {
        "novel": 0, "language": "French (original)", "count_mode": COUNT_MODES[0],
        "word_type": "All content words", "hide_names": True, "max_words": 200,
        "colormap": "viridis", "background": "white", "shape": "Rectangle",
        "font": "Atkinson Hyperlegible", "exclude_fr": [], "exclude_en": [],
    }
    for code, group in LEAVE_OUT.items():
        defaults[f"leave_{code}"] = group[2]
    if "out" in q:   # the ticked groups, for example out=names,address,speech
        ticked = q["out"].split(",")
        defaults["hide_names"] = "names" in ticked
        for code in LEAVE_OUT:
            defaults[f"leave_{code}"] = code in ticked
    if q.get("font") in [slug(f) for f in FONTS]:
        defaults["font"] = next(f for f in FONTS if slug(f) == q["font"])
    if q.get("novel") in NOVEL_SLUGS:
        defaults["novel"] = NOVEL_SLUGS.index(q["novel"])
    if q.get("lang") in LANG_CODES:
        defaults["language"] = LANG_CODES[q["lang"]]
    if q.get("count") in COUNT_CODES:
        defaults["count_mode"] = COUNT_CODES[q["count"]]
    if q.get("type") in TYPE_CODES:
        defaults["word_type"] = TYPE_CODES[q["type"]]
    if q.get("names") in ("show", "hide"):
        defaults["hide_names"] = q["names"] == "hide"
    if q.get("words", "").isdigit():
        defaults["max_words"] = min(400, max(50, int(q["words"]) // 25 * 25))
    if q.get("colours") in COLORMAPS:
        defaults["colormap"] = q["colours"]
    if q.get("bg") in BACKGROUNDS:
        defaults["background"] = q["bg"]
    if q.get("shape", "").capitalize() in SHAPES:
        defaults["shape"] = q["shape"].capitalize()
    for lang in ("fr", "en"):
        if q.get(f"x{lang}"):
            defaults[f"exclude_{lang}"] = list(dict.fromkeys(
                w.strip().lower() for w in q[f"x{lang}"].split(",") if w.strip()))
    if q.get("word"):
        st.session_state["study_word"] = q["word"]
    st.session_state.update(defaults)
    st.session_state["settings_loaded"] = True


# ---------------------------------------------------------------------------
# Sidebar
# ---------------------------------------------------------------------------
st.sidebar.title("Settings")

labels = [f"{w['fr']} ({w['en']}, {w['year']})" if w["fr"] != w["en"] else f"{w['fr']} ({w['year']})"
          for w in WORKS]
work_index = st.sidebar.selectbox("Choose a novel", range(len(WORKS)),
                                  format_func=lambda i: labels[i], key="novel")
language = st.sidebar.radio("Word cloud language", list(LANG_CHOICES), key="language")
langs = LANG_CHOICES[language]

font = st.sidebar.selectbox(
    "Font (page and word cloud)", list(FONTS), key="font",
    help="\n\n".join(f"**{name}**: {f['about']}" for name, f in FONTS.items())
         + "\n\nTo make everything bigger, use your browser's zoom (Ctrl and + on Windows, "
           "Cmd and + on a Mac).")
st.sidebar.caption(FONTS[font]["about"])
st.markdown(font_css(font), unsafe_allow_html=True)

st.sidebar.subheader("What to count")
count_mode = st.sidebar.radio(
    "Count words as", COUNT_MODES, key="count_mode",
    help="**Dictionary form** counts all the forms of a word as one word, the form you "
         "would look up in a dictionary.\n\n"
         "English: *was*, *is* and *were* all count as *be*; *children* counts as *child*; "
         "*went* counts as *go*.\n\n"
         "French: *était*, *sont* and *fut* (was, are, was) all count as *être* (to be); "
         "*belle* and *beaux* (beautiful) count as *beau*.\n\n"
         "**Exact word form** counts each spelling separately, so *was* and *is* are two "
         "different words.")
word_type = st.sidebar.selectbox(
    "Word types", list(WORD_TYPES), key="word_type",
    help="**Nouns** name people, things and ideas: *woman*, *house*, *money* "
         "(*femme*, *maison*, *argent*).\n\n"
         "**Adjectives** describe them: *poor*, *young* (*pauvre*, *jeune*).\n\n"
         "**Verbs** are actions and states: *love*, *go* (*aimer*, *aller*).\n\n"
         "**Adverbs** describe how, when or how much: *soon*, *very* (*bientôt*, *très*).\n\n"
         "**Names** are characters and places: *Rastignac*, *Paris*.")

st.sidebar.subheader("Words to leave out")
st.sidebar.caption("Word cloud makers usually leave out words that are very frequent but "
                   "say little about the story. Tick the groups to leave out. Hover over a ? "
                   "to see every word in a group.")
hide_names = st.sidebar.checkbox(
    "Character and place names · Rastignac, Paris", key="hide_names",
    disabled=word_type != "All content words",
    help="Names such as Rastignac or Vautrin often fill the cloud. Leave them out to see "
         "the vocabulary. (Only for All content words.)")
for code, (label, examples, _, fr_words, en_words) in LEAVE_OUT.items():
    st.sidebar.checkbox(
        f"{label} · {examples}", key=f"leave_{code}",
        help=f"**French:** {', '.join(fr_words.split())}\n\n"
             f"**English:** {', '.join(en_words.split())}")
st.sidebar.caption("Little words such as *the*, *and*, *of* (*le*, *et*, *de*) are always "
                   "left out. To remove one particular word, use the box above the word "
                   "cloud.")

pos_list = list(WORD_TYPES[word_type])
if word_type == "All content words" and hide_names:
    pos_list.remove("PROPN")
pos_list = tuple(pos_list)

# Words left out by the ticked groups, by language.
group_words = {lang: tuple(sorted({w for code, group in LEAVE_OUT.items()
                                   if st.session_state[f"leave_{code}"]
                                   for w in group[3 if lang == "fr" else 4].split()}))
               for lang in ("fr", "en")}

with st.sidebar.expander("Appearance"):
    max_words = st.slider("Maximum words", 50, 400, step=25, key="max_words")
    colormap = st.selectbox(
        "Colour scheme", COLORMAPS, key="colormap", format_func=COLORMAP_NAMES.get,
        help="The first five schemes change evenly from dark to light, so they stay easy "
             "to tell apart for people with colour blindness. **Blue and yellow** is "
             "designed especially for them.")
    background = st.selectbox("Background", BACKGROUNDS, key="background",
                              format_func=BACKGROUND_NAMES.get)
    shape = st.selectbox("Shape", SHAPES, key="shape")
    uploaded = st.file_uploader(
        "Or upload your own shape (dark shape on white background)", type=["png", "jpg", "jpeg"])
upload_bytes = uploaded.getvalue() if uploaded else None

# ---------------------------------------------------------------------------
# Main page
# ---------------------------------------------------------------------------
work = WORKS[work_index]
st.title("Balzac Word Clouds")
st.caption("Word clouds and vocabulary study for the novels of Honoré de Balzac, in the "
           "original French or in English translation. Texts from Project Gutenberg.")
st.subheader(f"{work['fr']} ({work['year']})")
if work["fr"] != work["en"]:
    st.caption(f"English title: *{work['en']}*")

tab_cloud, tab_vocab, tab_study = st.tabs(["Word cloud", "Vocabulary", "Word study"])


def prepare(lang):
    """Analyse a text, showing progress the first time. Returns False on failure."""
    try:
        with st.spinner(f"Reading and analysing the {LANG_NAME[lang].lower()} "
                        "(the first time can take up to a minute)..."):
            analyse(work_index, lang)
        return True
    except ConnectionError:
        st.error("Project Gutenberg could not be reached. Please try again in a few minutes.")
    except ValueError as e:
        st.error(f"The text could not be prepared: {e}")
    return False


# ----- Vocabulary tab (run before Word study, which it can send a word to) -----
with tab_vocab:
    st.markdown("The most frequent French words in the novel, by dictionary form, with "
                "their English meanings. Names and very common words are left out. "
                "**Click a row** to study that word in the Word study tab.")
    st.caption("No French needed: every word comes with its English meaning. *(m.)* and "
               "*(f.)* show whether a French noun is masculine or feminine, which decides "
               "the words used with it (*le*/*la*, *un*/*une*).")
    if prepare("fr"):
        df_fr, sentences_fr = analyse(work_index, "fr")
        table = lemma_table(work_index)

        c1, c2, c3 = st.columns([2, 1, 1])
        vocab_types = c1.multiselect(
            "Word types", ["Nouns", "Adjectives", "Verbs", "Adverbs"],
            default=["Nouns", "Adjectives", "Verbs", "Adverbs"], key="vocab_types")
        n_words = c2.slider("Number of words", 10, 200, 50, step=10, key="vocab_n")
        show_meanings = c3.toggle("English meanings", value=True, key="vocab_meanings",
                                  help="Looked up on Wiktionary, the free dictionary.")

        wanted = {"Nouns": "NOUN", "Adjectives": "ADJ", "Verbs": "VERB", "Adverbs": "ADV"}
        vocab = table[table["pos"].isin([wanted[t] for t in vocab_types])].head(n_words).copy()
        vocab["rank"] = range(1, len(vocab) + 1)   # rank within this list, without names

        meanings = {}
        if show_meanings and len(vocab):
            meanings = lookup_many(list(vocab["lemma"]))
            missing = sum(1 for m in meanings.values() if m is None)
            if missing:
                st.warning(f"Wiktionary did not answer for {missing} words. "
                           "Reload the page to try again.")

        vocab["Word"] = [with_article(l, p, g) for l, p, g in
                         zip(vocab["lemma"], vocab["pos"], vocab["gender"])]
        vocab["Type"] = vocab["pos"].map(POS_NAME)
        vocab["Gender"] = [gender_name(p, g) for p, g in zip(vocab["pos"], vocab["gender"])]
        vocab["Meaning"] = [short_meaning(meanings.get(l), p) for l, p in
                            zip(vocab["lemma"], vocab["pos"])]
        columns = ["rank", "Word", "Type", "Gender", "count"] + (["Meaning"] if show_meanings else [])
        shown = vocab[columns].rename(columns={"rank": "Rank", "count": "Count"})

        event = st.dataframe(shown, hide_index=True, on_select="rerun",
                             selection_mode="single-row", key="vocab_table")
        rows = event.selection.rows if event and event.selection else []
        if rows and rows[0] < len(vocab):
            picked = vocab.iloc[rows[0]]["lemma"]
            if st.session_state.get("_vocab_pick") != (work_index, picked):
                st.session_state["_vocab_pick"] = (work_index, picked)
                st.session_state["study_word"] = picked
            st.success(f"**{picked}** is ready in the Word study tab.")

        if len(vocab):
            with st.spinner("Preparing downloads..."):
                examples = {l: example_sentence(df_fr, sentences_fr, l) for l in vocab["lemma"]}
            name = slug(work["fr"])
            records = list(zip(vocab["rank"], vocab["Word"], vocab["Type"], vocab["Gender"],
                               vocab["count"], vocab["Meaning"], vocab["lemma"]))
            full = to_csv(
                [(rank, w, t, g, n, m, examples[lem]) for rank, w, t, g, n, m, lem in records],
                ["Rank", "Word", "Type", "Gender", "Count", "Meaning", "Example"], bom=True)
            anki = to_csv(
                [(w, (m or "") + (f"<br><br><i>{html.escape(examples[lem])}</i>"
                                  if examples[lem] else ""))
                 for _, w, _, _, _, m, lem in records], None)
            d1, d2 = st.columns(2)
            d1.download_button("Download vocabulary list (CSV)", full, mime="text/csv",
                               file_name=f"balzac_{name}_vocabulary.csv",
                               help="Opens in Excel, Numbers or Google Sheets.")
            d2.download_button("Download flashcards for Anki (CSV)", anki, mime="text/csv",
                               file_name=f"balzac_{name}_flashcards.csv",
                               help="Front: the word with its article. Back: the meaning and "
                                    "an example sentence from the novel. In Anki, use "
                                    "File > Import and allow HTML.")
            if not show_meanings:
                st.caption("Turn on English meanings to include them in the downloads.")

# ----- Word study tab -----
with tab_study:
    if prepare("fr"):
        df_fr, sentences_fr = analyse(work_index, "fr")
        table = lemma_table(work_index)
        options = list(table["lemma"].head(4000))
        if st.session_state.get("study_word") not in options:
            st.session_state["study_word"] = options[0]
        counts = dict(zip(table["lemma"], table["count"]))

        word = st.selectbox(
            "Choose a French word (type to search)", options, key="study_word",
            format_func=lambda w: f"{w} ({counts[w]})",
            help="Words are listed from most to least frequent, with how many times each "
                 "appears. Not sure of the French? Find the word in the Vocabulary tab by "
                 "its English meaning and click it.")
        info = table[table["lemma"] == word].iloc[0]
        rows = df_fr[df_fr["lemma"] == word]
        forms = rows["form"].astype(str).value_counts()
        lower_forms = rows["lower"].astype(str).value_counts()

        left, right = st.columns([1, 2])
        with left:
            st.markdown(f"## {with_article(word, info['pos'], info['gender'])}")
            details = [POS_NAME.get(info["pos"], info["pos"])]
            if gender_name(info["pos"], info["gender"]):
                details.append(gender_name(info["pos"], info["gender"]))
            st.markdown(" · ".join(details))
            speak_button(word)
            st.metric("Times in this novel", f"{info['count']:,}",
                      help=f"Rank {info['rank']:,} of {len(table):,} content words.")
            st.caption(f"Rank {info['rank']:,} of {len(table):,} content words")
            st.markdown("**Forms in this novel**  \n" + ", ".join(
                f"{f} ({n})" for f, n in lower_forms.head(10).items()))

        with right:
            st.markdown("**English meanings** (from Wiktionary)")
            entries = lookup_meanings(word)
            if entries is None:
                st.warning("Wiktionary could not be reached. Try again in a moment.")
            elif not entries:
                st.info("No entry found on Wiktionary for this word.")
            else:
                wanted = WIKT_POS.get(info["pos"])
                entries = sorted(entries, key=lambda e: e[0] != wanted)
                for entry_pos, defs in entries[:3]:
                    st.markdown(f"*{entry_pos.lower()}*")
                    st.markdown("\n".join(f"{i}. {d}" for i, d in enumerate(defs, 1)))
            st.markdown(f"[See the full entry on Wiktionary]"
                        f"(https://en.wiktionary.org/wiki/{quote(word)}#French)")

        st.divider()
        st.markdown(f"### *{word}* in context")
        sids = sorted(rows["sent"].unique())
        c1, c2 = st.columns([1, 2])
        n_show = c1.slider("Examples to show", 5, 50, 10, step=5, key="kwic_n")
        order = c2.radio("Which examples", ["Spread across the novel", "In order from the start"],
                         horizontal=True, key="kwic_order")
        if order == "Spread across the novel" and len(sids) > n_show:
            picks = [sids[round(i * (len(sids) - 1) / (n_show - 1))] for i in range(n_show)]
            picks = sorted(set(picks))
        else:
            picks = sids[:n_show]
        st.caption(f"{len(picks)} of {len(sids):,} sentences using *{word}*. "
                   "The percentage shows how far into the novel each one is.")
        all_forms = set(forms.index) | set(lower_forms.index)
        for sid in picks:
            pct = round(100 * sid / max(1, len(sentences_fr) - 1))
            st.markdown(f"`{pct:>3}%` {highlight(sentences_fr[sid], all_forms)}")

# ----- Word cloud tab -----
with tab_cloud:
    if upload_bytes is not None and isinstance(shape_mask(shape, upload_bytes), str):
        st.warning("The uploaded image has almost no dark area, so the rectangle shape is used instead.")
    columns = st.columns(len(langs))
    for col, lang in zip(columns, langs):
        with col:
            if len(langs) > 1:
                st.markdown(f"#### {LANG_NAME[lang]}")
            if not prepare(lang):
                continue

            # Remove single words: pick from this cloud's most frequent words, or type one.
            # The list is kept in exclude_<lang>, which survives while the box is hidden.
            before, _ = word_counts(work_index, lang, count_mode, pos_list, group_words[lang])
            removed = st.session_state[f"exclude_{lang}"]
            options = list(dict.fromkeys(removed + [k.lower() for k in before["key"].head(150)]))
            st.session_state[f"_remove_{lang}"] = removed
            st.multiselect(
                "Remove words from this cloud", options, key=f"_remove_{lang}",
                accept_new_options=True, placeholder="Pick a word, or type one",
                on_change=lambda lang=lang: st.session_state.update(
                    {f"exclude_{lang}": list(dict.fromkeys(
                        w.strip().lower() for w in st.session_state[f"_remove_{lang}"]
                        if w.strip()))}),
                help="The list starts with the most frequent words in this cloud. You can "
                     "also type any other word and press Enter.")
            extra = tuple(sorted(set(group_words[lang]) | set(st.session_state[f"exclude_{lang}"])))

            png = build_cloud(work_index, lang, count_mode, pos_list, extra,
                              max_words, colormap, background, shape, upload_bytes, font)
            counts, total = word_counts(work_index, lang, count_mode, pos_list, extra)
            if png is None:
                st.info("No words match these settings.")
                continue
            st.image(png, caption="Most frequent: " + ", ".join(counts["display"].head(10)))
            st.caption(f"{total:,} words in the text; {len(counts):,} different "
                       f"{'dictionary forms' if count_mode == COUNT_MODES[0] else 'words'} "
                       "counted after leaving out common words.")
            st.download_button(
                "Download PNG", png, mime="image/png", key=f"download_{lang}",
                file_name=f"balzac_{slug(work['fr'])}_{lang}.png")
            with st.expander("Top 20 words"):
                top = counts.head(20)
                st.dataframe(pd.DataFrame({"Word": top["display"], "Count": top["count"]},
                                          index=range(1, len(top) + 1)))

# ---------------------------------------------------------------------------
# Keep the page address in step with the settings, so it can be shared
# ---------------------------------------------------------------------------
params = {
    "novel": NOVEL_SLUGS[work_index],
    "lang": code_of(LANG_CODES, language),
    "count": code_of(COUNT_CODES, count_mode),
    "type": code_of(TYPE_CODES, word_type),
    "out": ",".join((["names"] if hide_names else [])
                    + [code for code in LEAVE_OUT if st.session_state[f"leave_{code}"]]),
    "words": str(max_words),
    "colours": colormap,
    "bg": background,
    "shape": shape.lower(),
    "font": slug(font),
}
for lang in ("fr", "en"):
    if st.session_state[f"exclude_{lang}"]:
        params[f"x{lang}"] = ",".join(st.session_state[f"exclude_{lang}"])
if st.session_state.get("study_word"):
    params["word"] = st.session_state["study_word"]
if dict(st.query_params) != params:
    st.query_params.from_dict(params)

st.divider()
fr_src = f"[Project Gutenberg #{work['fr_id']}](https://www.gutenberg.org/ebooks/{work['fr_id']})"
if work["vol"]:
    fr_src += f", from *La Comédie humaine*, volume {work['vol']} (Furne edition)"
en_src = f"[Project Gutenberg #{work['en_id']}](https://www.gutenberg.org/ebooks/{work['en_id']})"
st.markdown(f"**Sources.** French text: {fr_src}. English translation: {en_src}. "
            "English meanings: [Wiktionary](https://en.wiktionary.org), CC BY-SA.")
st.caption("**Share this view:** the address in your browser's address bar holds the current "
           "settings and word. Copy it to send students to exactly this page. "
           "An uploaded shape is not included.")

with st.expander("How it works"):
    st.markdown(
        "- Most of Balzac's novels are on Project Gutenberg in French only as part of the "
        "18 volumes of *La Comédie humaine*. The app downloads the volume and cuts out the "
        "chosen novel using its headings.\n"
        "- The spaCy language library reads each sentence, finds each word's dictionary "
        "form (*was* → *be*; in French, *était* → *être*), its word type and, for French "
        "nouns, its gender. It is accurate for most words but makes some mistakes, "
        "especially with 19th-century French spellings such as *enfans* for *enfants* "
        "(children).\n"
        "- The groups of words you can leave out follow the usual practice of word cloud "
        "makers: frequent words that tell you little about the story.\n"
        "- English meanings come from Wiktionary as you browse, and are kept for later "
        "visitors.\n"
        "- Results are cached, so returning to a novel you have already viewed is instant."
    )
