"""Text normalisation and word splitting for the keyword search (BM25)."""
import re
import unicodedata

_WORD = re.compile(r"\w+", re.UNICODE)
# apostrophe-like marks inside words (Uzbek o'/g' are written with several different characters)
_APOS = re.compile(r"(?<=\w)['’ʻʼ`‘](?=\w)")
STOP_EN = set("""a an the and or with without of in on for to at by from is are it its this that i im i'm
me my looking look want need find search some any very""".split())


def normalise(s):
    s = unicodedata.normalize("NFKC", s).lower()
    return _APOS.sub("", s)          # ko'ylak / ko‘ylak / koylak -> koylak


def stem(w):
    """A very small English suffix stripper (stripes/striped/striping -> strip). Applied to Latin-script words only."""
    if not w.isascii() or len(w) <= 3:
        return w
    for suf, rep, min_len in (("ies", "y", 5), ("sses", "ss", 5), ("ing", "", 6), ("ed", "", 5),
                              ("es", "", 5), ("s", "", 4)):
        if w.endswith(suf) and len(w) >= min_len and not w.endswith("ss"):
            w = w[: len(w) - len(suf)] + rep
            break
    if w.endswith("e") and len(w) > 4:   # stripe -> strip, sleeve -> sleev (both sides get the same)
        w = w[:-1]
    return w


def tokens(s):
    return [stem(w) for w in _WORD.findall(normalise(s)) if w not in STOP_EN]
