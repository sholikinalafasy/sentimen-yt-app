import os
import re
import html
import unicodedata
import pandas as pd
from typing import Dict, List, Tuple, Pattern

# =========================
# CLEANING (P1)
# =========================
KEEP_NUMBERS = False  # P1 Anda: angka dihapus

RE_URL        = re.compile(r'https?://\S+|www\.\S+', re.IGNORECASE)
RE_MENTION    = re.compile(r'@\w+')
RE_HASHTAG    = re.compile(r'#\w+')
RE_HTMLTAG    = re.compile(r'<[^>]+>')
RE_MULTISPACE = re.compile(r'\s+')
RE_REPEATED   = re.compile(r'(.)\1{2,}', re.DOTALL)  # huruf berulang >=3 -> 1 huruf
RE_NONALNUM   = re.compile(r'[^0-9A-Za-zÀ-ÖØ-öø-ÿĀ-žḀ-ỿ\s]')

EMOJI_PATTERN = re.compile(
    "["
    "\U0001F600-\U0001F64F"
    "\U0001F300-\U0001F5FF"
    "\U0001F680-\U0001F6FF"
    "\U0001F1E0-\U0001F1FF"
    "\U00002700-\U000027BF"
    "\U0001F900-\U0001F9FF"
    "\U00002600-\U000026FF"
    "\U00002B00-\U00002BFF"
    "]+",
    flags=re.UNICODE,
)

def _strip_clean(s: str) -> str:
    if not isinstance(s, str):
        s = str(s)
    s = s.replace("\ufeff", "").replace("\u200b", "").replace("\xa0", "")
    s = unicodedata.normalize("NFKC", s)
    return s.strip().lower()

def remove_emoji(text: str) -> str:
    return EMOJI_PATTERN.sub(" ", text)

def clean_text(text: str) -> str:
    if not isinstance(text, str):
        return ""

    t = html.unescape(text)
    t = RE_MENTION.sub(" ", t)
    t = RE_HASHTAG.sub(" ", t)
    t = RE_URL.sub(" ", t)
    t = RE_HTMLTAG.sub(" ", t)
    t = t.replace("\n", " ").replace("\r", " ").replace("\t", " ")
    t = remove_emoji(t)

    if not KEEP_NUMBERS:
        t = re.sub(r"\d+", " ", t)

    t = RE_NONALNUM.sub(" ", t)
    t = RE_REPEATED.sub(r"\1", t)
    t = RE_MULTISPACE.sub(" ", t).strip()
    return t

def case_fold(text: str) -> str:
    return text.lower() if isinstance(text, str) else ""

# =========================
# NORMALISASI (P1)
# =========================

# Frasa multi-kata (opsional; sesuaikan dengan eksperimen Anda)
PHRASE_NORM = {
    "ga ada": "tidak ada",
    "gak ada": "tidak ada",
    "nggak tau": "tidak tahu",
    "gk tau": "tidak tahu",
}

def compile_phrase_regexes(phrase_norm: Dict[str, str] = None) -> List[Tuple[Pattern, str]]:
    phrase_norm = phrase_norm or {}
    return [(re.compile(rf"\b{re.escape(src)}\b"), tgt) for src, tgt in phrase_norm.items()]

def read_colloquial_lexicon(path: str) -> Dict[str, str]:
    """
    colloquial-indonesian-lexicon.csv: kolom slang,formal (delimiter biasanya koma)
    """
    df = pd.read_csv(path, dtype=str, encoding="utf-8-sig")
    if "slang" not in df.columns or "formal" not in df.columns:
        raise ValueError("Format colloquial lexicon tidak sesuai (butuh kolom slang & formal).")
    df = df[["slang", "formal"]].dropna()
    df["slang"] = df["slang"].map(_strip_clean)
    df["formal"] = df["formal"].map(_strip_clean)
    df = df[(df["slang"] != "") & (df["formal"] != "")]
    return dict(zip(df["slang"], df["formal"]))

def read_private_normalization(path: str) -> Dict[str, str]:
    """
    kamus_normalisasi.csv: kolom slang;baku (delimiter ';')
    """
    # coba baca dengan ';' dulu (sesuai file Anda)
    df = pd.read_csv(path, dtype=str, sep=";", encoding="utf-8-sig")
    # jika ternyata delimiter bukan ';', fallback otomatis
    if df.shape[1] == 1:
        df = pd.read_csv(path, dtype=str, sep=None, engine="python", encoding="utf-8-sig")

    if "slang" not in df.columns or "baku" not in df.columns:
        raise ValueError("Format kamus_normalisasi.csv tidak sesuai (butuh kolom slang & baku).")

    df = df[["slang", "baku"]].dropna()
    df["slang"] = df["slang"].map(_strip_clean)
    df["baku"] = df["baku"].map(_strip_clean)
    df = df[(df["slang"] != "") & (df["baku"] != "")]
    return dict(zip(df["slang"], df["baku"]))

def build_norm_map(public_lexicon_path: str, private_lexicon_path: str) -> Dict[str, str]:
    """
    Gabung: public_map lalu ditimpa private_map (private menang).
    """
    public_map = read_colloquial_lexicon(public_lexicon_path) if public_lexicon_path else {}
    private_map = read_private_normalization(private_lexicon_path) if private_lexicon_path else {}
    merged = dict(public_map)
    merged.update(private_map)  # private override
    return merged

def normalize_text(text: str, norm_map: Dict[str, str], phrase_regexes: List[Tuple[Pattern, str]]) -> str:
    if not text:
        return ""

    t = text

    # 1) normalisasi frasa dulu
    for rx, tgt in phrase_regexes:
        t = rx.sub(tgt, t)

    # 2) normalisasi token per kata
    if not norm_map:
        return t

    punct_strip = ".,!?;:()[]{}\"'"
    out_tokens = []
    for tok in t.split():
        raw = tok
        core = raw.strip(punct_strip)
        left = raw[:len(raw) - len(raw.lstrip(punct_strip))]
        right = raw[len(raw.rstrip(punct_strip)):]
        repl = norm_map.get(_strip_clean(core), core)
        out_tokens.append(f"{left}{repl}{right}")

    return " ".join(out_tokens)

def preprocess_p1(text: str, norm_map: Dict[str, str], phrase_regexes: List[Tuple[Pattern, str]]) -> str:
    """
    P1: cleaning -> case folding -> normalisasi
    """
    t = clean_text(text)
    t = case_fold(t)
    t = normalize_text(t, norm_map=norm_map, phrase_regexes=phrase_regexes)
    return t
