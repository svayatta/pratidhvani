"""Indic text utilities: transliteration, syllable counts, CER, aligner tokens.

The aligner's default romanizer (unidecode) drops the inherent vowel, so
"ನಿಮ್ಮ ಮನೆ" becomes "nimm mne". `translit` keeps the inherent 'a' unless a
virama or vowel sign follows, and outputs only a-z for the MMS CTC vocabulary.

Other Brahmic scripts are handled by mapping them into the Kannada block
first: Unicode lays out Devanagari, Bengali, Gurmukhi, Gujarati, Odia, Tamil,
Telugu, Kannada and Malayalam in parallel 128-codepoint blocks, so the same
offset is the same letter or sign. Odia ୟ (ya) and ୱ (wa) have no Kannada twin
and Odia ଯ is pronounced "ja", so those are mapped explicitly. Scripts outside
these blocks (for example Urdu) transliterate to an empty string.
"""
import re
import unicodedata

V = {"ಅ": "a", "ಆ": "aa", "ಇ": "i", "ಈ": "ii", "ಉ": "u", "ಊ": "uu", "ಋ": "ru", "ಎ": "e", "ಏ": "ee",
     "ಐ": "ai", "ಒ": "o", "ಓ": "oo", "ಔ": "au"}
M = {"ಾ": "aa", "ಿ": "i", "ೀ": "ii", "ು": "u", "ೂ": "uu", "ೃ": "ru", "ೆ": "e", "ೇ": "ee", "ೈ": "ai",
     "ೊ": "o", "ೋ": "oo", "ೌ": "au"}
C = {"ಕ": "k", "ಖ": "kh", "ಗ": "g", "ಘ": "gh", "ಙ": "n", "ಚ": "ch", "ಛ": "chh", "ಜ": "j", "ಝ": "jh",
     "ಞ": "n", "ಟ": "t", "ಠ": "th", "ಡ": "d", "ಢ": "dh", "ಣ": "n", "ತ": "t", "ಥ": "th", "ದ": "d",
     "ಧ": "dh", "ನ": "n", "ಪ": "p", "ಫ": "ph", "ಬ": "b", "ಭ": "bh", "ಮ": "m", "ಯ": "y", "ರ": "r",
     "ಱ": "r", "ಲ": "l", "ವ": "v", "ಶ": "sh", "ಷ": "sh", "ಸ": "s", "ಹ": "h", "ಳ": "l", "ೞ": "l"}
VIRAMA, ANUSVARA, VISARGA, NUKTA = "್", "ಂ", "ಃ", "಼"
STAR = "<star>"

KANNADA_BLOCK = 0x0C80
BRAHMIC_BLOCKS = (0x0900, 0x0980, 0x0A00, 0x0A80, 0x0B00, 0x0B80, 0x0C00, 0x0D00)
NUKTA_OFFSET = 0x3C
# Letters with no Kannada letter at the same offset: Devanagari candra vowels, Tamil and
# Malayalam ன and ழ, Malayalam chillu letters (consonant + virama), Bengali khanda ta,
# Gurmukhi tippi (a nasal, like anusvara) and rra (ੜ), Assamese ra and wa, Odia ya (ୟ) and wa
EXCEPTIONS = {"\u090D": "ಎ", "\u0911": "ಒ", "\u0945": "ೆ", "\u0949": "ೊ",
              "\u0BA9": "ನ", "\u0D29": "ನ", "\u0BB4": "ೞ", "\u0D34": "ೞ",
              "\u0D7A": "ಣ್", "\u0D7B": "ನ್", "\u0D7C": "ರ್", "\u0D7D": "ಲ್", "\u0D7E": "ಳ್", "\u0D7F": "ಕ್",
              "\u09CE": "ತ್", "\u0A70": "ಂ", "\u09F0": "ರ", "\u09F1": "ವ", "\u0B5F": "ಯ", "\u0B71": "ವ",
              "\u0A5C": "ಡ"}  # Gurmukhi rra
# Odia letters that share an offset with Kannada but are read differently: ଯ is said "ja",
# except after a virama, where it is the ya-phala of words like ସତ୍ଯ.
ODIA_YA = "\u0B2F"
# Gurmukhi addak doubles the consonant after it (ਪੱਕਾ is pakkaa): spell it as that
# consonant + virama, so it lands on a Kannada conjunct. Before an aspirated stop
# it doubles the plain stop (ਦੁੱਧ is duddha, not dudhdha)
ADDAK = re.compile("\u0A71([\u0A15-\u0A39]\u0A3C?)")
# Aspirated stop -> its plain stop: ਖ ਘ ਛ ਝ ਠ ਢ ਥ ਧ ਫ ਭ -> ਕ ਗ ਚ ਜ ਟ ਡ ਤ ਦ ਪ ਬ
UNASPIRATED = {"\u0A16": "\u0A15", "\u0A18": "\u0A17", "\u0A1B": "\u0A1A", "\u0A1D": "\u0A1C",
               "\u0A20": "\u0A1F", "\u0A22": "\u0A21", "\u0A25": "\u0A24", "\u0A27": "\u0A26",
               "\u0A2B": "\u0A2A", "\u0A2D": "\u0A2C"}


def _geminate(m: re.Match) -> str:
    """The addak's consonant twice, the first with a virama; a nukta letter (ਖ਼ x, ਫ਼ f) is a
    fricative, not an aspirated stop, so it is doubled whole."""
    consonant = m.group(1)
    first = consonant if len(consonant) > 1 else UNASPIRATED.get(consonant, consonant)
    return first + "\u0A4D" + consonant


def _decompose_nukta(ch: str) -> str:
    """Split precomposed nukta letters (क़ -> क + ़) and nothing else.

    Full NFD would also split Tamil, Malayalam and Bengali two-part vowel
    signs (ோ -> ெ + ா), which would then transliterate as the wrong vowel.
    """
    d = unicodedata.decomposition(ch)
    if d and not d.startswith("<"):
        parts = [int(x, 16) for x in d.split()]
        if len(parts) == 2 and (parts[1] & 0x7F) == NUKTA_OFFSET:
            return chr(parts[0]) + chr(parts[1])
    return ch


def to_kannada_script(text: str) -> str:
    """Re-encode any parallel-block Brahmic script as Kannada; other characters unchanged."""
    out = []
    text = ADDAK.sub(_geminate, "".join(_decompose_nukta(c) for c in text))
    for ch in text:
        if ch == ODIA_YA:
            out.append("ಯ" if out and out[-1] == VIRAMA else "ಜ"); continue
        if ch in EXCEPTIONS:
            out.append(EXCEPTIONS[ch]); continue
        c = ord(ch)
        for base in BRAHMIC_BLOCKS:
            if base <= c < base + 0x80:
                ch = chr(c - base + KANNADA_BLOCK)
                break
        out.append(ch)
    return "".join(out)


def translit(word: str) -> str:
    word = to_kannada_script(word)
    out, i, n = [], 0, len(word)
    while i < n:
        ch = word[i]
        if ch in C:
            out.append(C[ch])
            j = i + 1
            if j < n and word[j] == NUKTA:
                j += 1
            if j < n and word[j] == VIRAMA:
                i = j + 1
            elif j < n and word[j] in M:
                out.append(M[word[j]]); i = j + 1
            else:
                out.append("a"); i = j
        elif ch in V:
            out.append(V[ch]); i += 1
        elif ch == ANUSVARA:
            out.append("m"); i += 1
        elif ch == VISARGA:
            out.append("h"); i += 1
        elif "a" <= ch.lower() <= "z":
            out.append(ch.lower()); i += 1
        else:
            i += 1  # punctuation, ZWJ/ZWNJ, digits
    return "".join(out)


def syllables(text: str) -> int:
    """Vowel groups in the transliteration: a cheap syllable count for rate checks."""
    return len(re.findall(r"[aeiou]+", " ".join(translit(w) for w in text.split())))


def romanize(text: str) -> str:
    """Letters-only transliteration, the reference string for CER."""
    return re.sub(r"[^a-z]", "", "".join(translit(w) for w in text.split()))


def cer(hyp: str, ref: str) -> float:
    """Character error rate: Levenshtein distance / reference length."""
    import numpy as np

    d = np.arange(len(hyp) + 1)
    for j, rc in enumerate(ref, 1):
        prev, d[0] = d[0], j
        for i, hc in enumerate(hyp, 1):
            prev, d[i] = d[i], min(d[i] + 1, d[i - 1] + 1, prev + (hc != rc))
    return d[len(hyp)] / max(1, len(ref))


def strip_stage_directions(text: str) -> str:
    return re.sub(r"\([^)]*\)", " ", text)


def strip_quotes(text: str) -> str:
    text = re.sub(r"[\"'‘’“”]", "", text)
    return re.sub(r"\s+", " ", text).strip()


def collapse_spaces(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip()


def star_tokens(text: str) -> tuple[list[str], list[str]]:
    """Aligner inputs: each word preceded by a <star> wildcard, plus a trailing <star>.

    The trailing <star> soaks up any audio after the last word so it is not
    glued onto that word. Returns ([], []) if no word transliterates.
    """
    toks, txt = [], []
    for w in text.split():
        lat = translit(w)
        if lat:
            toks += [STAR, " ".join(lat)]; txt += [STAR, w]
    if not toks:
        return [], []
    return toks + [STAR], txt + [STAR]


def split_sentences(text: str) -> list[str]:
    """Split after . ? ! । ॥ where white space or a new word follows.

    "ಒಂದು।ಎರಡು" (no space) gives two sentences. A number such as "3.5", a row
    of marks ("...") and a closing quote or bracket after the mark stay whole.
    """
    return [s for s in re.split(r"(?<=[.?!।॥])(?:\s+|(?=[^\s\d.?!।॥\"'”’)\]]))", text.strip()) if s]
