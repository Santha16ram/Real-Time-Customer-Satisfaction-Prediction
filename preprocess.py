import re
import string

# ── Suffix stemming (Porter-lite, no NLTK needed) ─────────────────────────
STEP1A = [
    ("sses", "ss"), ("ies",  "i"),  ("ss",   "ss"), ("s", ""),
]
STEP1B_RULES = [
    ("eed", "ee"), ("ed", ""), ("ing", ""),
]
STEP2 = [
    ("ational","ate"),("tional","tion"),("enci","ence"),("anci","ance"),
    ("izer","ize"),("bli","ble"),("alli","al"),("entli","ent"),
    ("eli","e"),("ousli","ous"),("ization","ize"),("ation","ate"),
    ("ator","ate"),("alism","al"),("iveness","ive"),("fulness","ful"),
    ("ousness","ous"),("aliti","al"),("iviti","ive"),("biliti","ble"),
]
STEP3 = [
    ("icate","ic"),("ative",""),("alize","al"),
    ("iciti","ic"),("ical","ic"),("ful",""),("ness",""),
]
STEP4 = [
    "al","ance","ence","er","ic","able","ible","ant","ement",
    "ment","ent","ion","ou","ism","ate","iti","ous","ive","ize",
]

def _has_vowel(s):
    return bool(re.search(r'[aeiou]', s))

def _measure(s):
    """Count VC sequences (simplified m)"""
    s = re.sub(r'^[^aeiou]+', '', s)
    s = re.sub(r'^[aeiou]+', '', s)
    return len(re.findall(r'[aeiou]+[^aeiou]+', s))

def stem(word):
    """Lightweight Porter-inspired stemmer — no external deps."""
    word = word.lower().strip()
    if len(word) <= 2:
        return word

    # Step 1a
    for sfx, rep in STEP1A:
        if word.endswith(sfx):
            word = word[:-len(sfx)] + rep
            break

    # Step 1b
    if word.endswith("eed"):
        base = word[:-3]
        if _measure(base) > 0:
            word = base + "ee"
    elif word.endswith("ed"):
        base = word[:-2]
        if _has_vowel(base):
            word = base
            for s, r in [("at","ate"),("bl","ble"),("iz","ize")]:
                if word.endswith(s):
                    word = word + r[len(s):]
                    break
    elif word.endswith("ing"):
        base = word[:-3]
        if _has_vowel(base):
            word = base

    # Step 1c: y → i
    if word.endswith("y") and len(word) > 2 and _has_vowel(word[:-1]):
        word = word[:-1] + "i"

    # Step 2
    if _measure(word) > 0:
        for sfx, rep in STEP2:
            if word.endswith(sfx):
                word = word[:-len(sfx)] + rep
                break

    # Step 3
    if _measure(word) > 0:
        for sfx, rep in STEP3:
            if word.endswith(sfx):
                word = word[:-len(sfx)] + rep
                break

    # Step 4
    if _measure(word) > 1:
        for sfx in STEP4:
            if word.endswith(sfx):
                base = word[:-len(sfx)]
                if sfx == "ion" and base and base[-1] in "st":
                    word = base
                elif sfx != "ion":
                    word = base
                break

    return word if word else word


# ── Rule-based lemmatizer (irregular + suffix rules) ─────────────────────
IRREGULAR = {
    "are":"be","is":"be","was":"be","were":"be","been":"be","being":"be",
    "has":"have","had":"have","having":"have",
    "does":"do","did":"do","doing":"do","done":"do",
    "went":"go","goes":"go","gone":"go","going":"go",
    "better":"good","best":"good","worse":"bad","worst":"bad",
    "bought":"buy","sold":"sell","wore":"wear","worn":"wear",
    "ran":"run","runs":"run","fell":"fall","fallen":"fall","fell":"fall",
    "felt":"feel","feels":"feel","kept":"keep","left":"leave",
    "tore":"tear","torn":"tear","ripped":"rip","shrunk":"shrink",
    "shrank":"shrink","faded":"fade","fades":"fade",
    "loved":"love","loves":"love","liked":"like","likes":"like",
    "hated":"hate","hates":"hate","returned":"return","returns":"return",
    "fits":"fit","fitted":"fit","flattering":"flatter",
}

LEMMA_RULES = [
    (r"ies$",  "y"),
    (r"ves$",  "f"),
    (r"(ss)$", r"\1"),
    (r"([^s])s$", r"\1"),
    (r"ing$",  ""),
    (r"ation$","ate"),
    (r"tions$","tion"),
    (r"ness$", ""),
    (r"ment$", ""),
    (r"ful$",  ""),
    (r"less$", ""),
    (r"ous$",  ""),
    (r"ly$",   ""),
    (r"er$",   ""),
    (r"est$",  ""),
    (r"ed$",   ""),
]

def lemmatize(word):
    """Rule-based lemmatizer — irregular table first, then suffix rules."""
    word = word.lower().strip()
    if word in IRREGULAR:
        return IRREGULAR[word]
    for pattern, replacement in LEMMA_RULES:
        result = re.sub(pattern, replacement, word)
        if result != word and len(result) > 2:
            return result
    return word


# ── Contraction map ───────────────────────────────────────────────────────
CONTRACTIONS = {
    "can't":"cannot","won't":"will not","n't":" not","i'm":"i am",
    "i've":"i have","i'll":"i will","i'd":"i would","you're":"you are",
    "you've":"you have","you'll":"you will","you'd":"you would",
    "he's":"he is","she's":"she is","it's":"it is","we're":"we are",
    "we've":"we have","we'll":"we will","we'd":"we would",
    "they're":"they are","they've":"they have","they'll":"they will",
    "they'd":"they would","that's":"that is","there's":"there is",
    "doesn't":"does not","didn't":"did not","wasn't":"was not",
    "weren't":"were not","isn't":"is not","aren't":"are not",
    "couldn't":"could not","wouldn't":"would not","shouldn't":"should not",
    "haven't":"have not","hasn't":"has not","hadn't":"had not",
}

def expand_contractions(text):
    for k, v in CONTRACTIONS.items():
        text = re.sub(re.escape(k), v, text, flags=re.IGNORECASE)
    return text


# ── Main pipeline ─────────────────────────────────────────────────────────
def preprocess_text(text, use_stemming=False, use_lemmatization=True):
    """
    Full preprocessing pipeline:
    1. Lowercase
    2. Expand contractions
    3. Strip HTML tags
    4. Remove special characters (keep letters, numbers, spaces)
    5. Tokenize
    6. Lemmatize (default) or stem (optional)
    7. Rejoin tokens

    Args:
        text            : raw review string
        use_stemming    : apply Porter-lite stemmer instead of lemmatizer
        use_lemmatization: apply rule-based lemmatizer (default True)

    Returns:
        Cleaned, normalised string ready for vectorisation.
    """
    if not text or not isinstance(text, str):
        return ""

    # 1. Lowercase
    text = text.lower()

    # 2. Expand contractions
    text = expand_contractions(text)

    # 3. Strip HTML tags
    text = re.sub(r'<[^>]+>', ' ', text)

    # 4. Remove special characters — keep letters, digits, spaces
    text = re.sub(r'[^a-z0-9\s]', ' ', text)

    # 5. Collapse multiple spaces
    text = re.sub(r'\s+', ' ', text).strip()

    # 6. Tokenize
    tokens = text.split()

    # 7. Morphological normalisation
    if use_stemming:
        tokens = [stem(tok) for tok in tokens]
    elif use_lemmatization:
        tokens = [lemmatize(tok) for tok in tokens]

    # 8. Rejoin
    return ' '.join(tokens)


# Convenience wrappers used in app.py
def preprocess_for_model(text):
    """Lemmatize — used for NB model inference."""
    return preprocess_text(text, use_stemming=False, use_lemmatization=True)

def preprocess_for_lexicon(text):
    """Stem — used for lexicon polarity scoring (preserves root signal)."""
    return preprocess_text(text, use_stemming=True, use_lemmatization=False)