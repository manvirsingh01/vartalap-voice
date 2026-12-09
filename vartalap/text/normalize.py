"""Text normalisation for English, Hindi and Hindi-English code-mixed input.

The acoustic model reads characters, not numbers: "₹2,500" must become words before synthesis or the model will
guess. Rules here are deliberately simple and deterministic; anything they don't cover passes through unchanged.
The language of a number is chosen from its sentence: Devanagari-dominant sentences get Hindi words.
"""

from __future__ import annotations

import re
import unicodedata

_HI_0_99 = (
    "शून्य एक दो तीन चार पाँच छह सात आठ नौ दस ग्यारह बारह तेरह चौदह पंद्रह सोलह सत्रह अठारह उन्नीस "
    "बीस इक्कीस बाईस तेईस चौबीस पच्चीस छब्बीस सत्ताईस अट्ठाईस उनतीस तीस इकतीस बत्तीस तैंतीस चौंतीस "
    "पैंतीस छत्तीस सैंतीस अड़तीस उनतालीस चालीस इकतालीस बयालीस तैंतालीस चवालीस पैंतालीस छियालीस "
    "सैंतालीस अड़तालीस उनचास पचास इक्यावन बावन तिरेपन चौवन पचपन छप्पन सत्तावन अट्ठावन उनसठ साठ "
    "इकसठ बासठ तिरेसठ चौंसठ पैंसठ छियासठ सड़सठ अड़सठ उनहत्तर सत्तर इकहत्तर बहत्तर तिहत्तर चौहत्तर "
    "पचहत्तर छिहत्तर सतहत्तर अठहत्तर उनासी अस्सी इक्यासी बयासी तिरासी चौरासी पचासी छियासी सत्तासी "
    "अट्ठासी नवासी नब्बे इक्यानबे बानबे तिरानबे चौरानबे पचानबे छियानबे सत्तानबे अट्ठानबे निन्यानबे"
).split()
assert len(_HI_0_99) == 100

_EN_ONES = "zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen " \
           "sixteen seventeen eighteen nineteen".split()
_EN_TENS = "_ _ twenty thirty forty fifty sixty seventy eighty ninety".split()

_DEVANAGARI_DIGITS = str.maketrans("०१२३४५६७८९", "0123456789")
_GURMUKHI_DIGITS = str.maketrans("੦੧੨੩੪੫੬੭੮੯", "0123456789")


def hindi_number(n: int) -> str:
    """Indian numbering: सौ, हज़ार, लाख, करोड़."""
    if n < 0:
        return "माइनस " + hindi_number(-n)
    if n < 100:
        return _HI_0_99[n]
    parts = []
    for value, word in ((10**7, "करोड़"), (10**5, "लाख"), (1000, "हज़ार"), (100, "सौ")):
        if n >= value:
            q, n = divmod(n, value)
            parts.append(f"{hindi_number(q)} {word}")
    if n:
        parts.append(_HI_0_99[n])
    return " ".join(parts)


def english_number(n: int) -> str:
    if n < 0:
        return "minus " + english_number(-n)
    if n < 20:
        return _EN_ONES[n]
    if n < 100:
        t, o = divmod(n, 10)
        return _EN_TENS[t] + ("-" + _EN_ONES[o] if o else "")
    for value, word in ((10**9, "billion"), (10**6, "million"), (1000, "thousand"), (100, "hundred")):
        if n >= value:
            q, r = divmod(n, value)
            return f"{english_number(q)} {word}" + (f" {english_number(r)}" if r else "")
    return str(n)


def _digits(s: str, hi: bool) -> str:
    words = _HI_0_99 if hi else _EN_ONES
    return " ".join(words[int(c)] for c in s)


def is_hindi_context(text: str) -> bool:
    deva = sum("ऀ" <= c <= "ॿ" for c in text)
    latin = sum(c.isascii() and c.isalpha() for c in text)
    return deva > latin


_NUM = re.compile(r"(?:(?P<cur>[₹$])\s?)?(?P<num>\d[\d,]*)(?P<dec>\.\d+)?(?:\s?(?P<pct>%))?")
_YEAR_HINT = re.compile(r"^(1[5-9]|20)\d\d$")


def _number_to_words(m: re.Match, hi: bool) -> str:
    raw = m.group("num").replace(",", "")
    cur, dec, pct = m.group("cur"), m.group("dec"), m.group("pct")
    if len(raw) > 12:  # phone numbers, ids: read digit by digit
        return _digits(raw, hi)
    n = int(raw)
    if not hi and not cur and not dec and not pct and _YEAR_HINT.match(raw) and not (2000 <= n <= 2009):
        words = f"{english_number(n // 100)} {english_number(n % 100) if n % 100 else 'hundred'}"
        if 0 < n % 100 < 10:
            words = f"{english_number(n // 100)} oh {english_number(n % 100)}"
    else:
        words = hindi_number(n) if hi else english_number(n)
    if dec:
        words += (" दशमलव " if hi else " point ") + _digits(dec[1:], hi)
    if pct:
        words += " प्रतिशत" if hi else " percent"
    if cur == "₹":
        words += " रुपये" if hi else " rupees"
    elif cur == "$":
        words += " डॉलर" if hi else " dollars"
    return words


_ABBR_EN = {"Dr.": "Doctor", "Mr.": "Mister", "Mrs.": "Missus", "Ms.": "Miz", "St.": "Saint", "vs.": "versus",
            "etc.": "et cetera", "e.g.": "for example", "i.e.": "that is"}
_SYMBOLS = {"&": (" and ", " और "), "@": (" at ", " ऐट "), "+": (" plus ", " प्लस "), "=": (" equals ", " बराबर ")}


def normalize_text(text: str) -> str:
    text = unicodedata.normalize("NFC", text)
    text = text.translate(_DEVANAGARI_DIGITS).translate(_GURMUKHI_DIGITS)
    text = re.sub(r"[​﻿]", "", text)  # keep ZWJ/ZWNJ: they change Devanagari conjuncts
    text = re.sub(r"[“”«»]", '"', text)
    text = re.sub(r"[‘’]", "'", text)
    text = text.replace("…", "...").replace("–", "-").replace("—", ", ")

    out = []
    for sent in re.split(r"(?<=[.!?।॥])\s+", text):
        hi = is_hindi_context(sent)
        if not hi:
            for k, v in _ABBR_EN.items():
                sent = sent.replace(k, v)
        for sym, (en, hn) in _SYMBOLS.items():
            sent = sent.replace(sym, hn if hi else en)
        sent = _NUM.sub(lambda m: _number_to_words(m, hi), sent)
        out.append(sent)
    text = " ".join(out)
    text = re.sub(r"\s+", " ", text).strip()
    text = re.sub(r"\s+([,.!?।])", r"\1", text)
    return text
