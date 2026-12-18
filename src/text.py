"""English text -> phoneme chunks of at most 510 symbols. Splitting follows the original Kokoro pipeline."""
import copy, re, threading
from misaki import en, espeak
LIMIT = 510
join = lambda ts: "".join((t.phonemes or "") + (" " if t.whitespace else "") for t in ts).strip()

class TextError(Exception):
    """The text cannot be turned into phonemes"""

def fit(ts, limit):
    """Split any token longer than limit, at a space inside it if there is one, so nothing has to be dropped."""
    for t in ts:
        while len(p := t.phonemes or "") > limit:
            k = p.rfind(" ", 1, limit + 1); space = k > 0; k = k if space else limit
            a, t = copy.copy(t), copy.copy(t); a.phonemes, a.whitespace, t.phonemes = p[:k], " " if space else "", p[k + space:]
            yield a
        yield t

class Text:
    def __init__(self): self.g, self.lock = {}, threading.Lock(); self.g2p(False)
    def g2p(self, british):
        if british not in self.g:
            self.g[british] = en.G2P(trf=False, british=british, fallback=espeak.EspeakFallback(british=british), unk="")
        return self.g[british]
    @staticmethod
    def cut(ts, limit):
        """Index to split at: last sentence end, else clause, else comma, else as much as fits."""
        n, fit = 0, 0
        for i, t in enumerate(ts):
            n += len(t.phonemes or "")
            if n > limit: break
            n += bool(t.whitespace); fit = i + 1
        if fit == len(ts): return fit
        for marks in ("!.?…", ":;", ",—"):
            for i in range(fit - 1, -1, -1):
                if ts[i].phonemes and ts[i].phonemes in marks:
                    return i + 2 if i + 1 < fit and ts[i + 1].phonemes in (")", "”") else i + 1
        return max(fit, 1)
    def chunks(self, text, british=False, limit=LIMIT, quick=False):
        """quick: for streaming, a short first chunk (one sentence) and a medium second one, so playback starts soon and never stalls."""
        done = 0
        for para in re.split(r"\n+", text.strip()):
            while para.strip():
                part, para = para, ""
                if len(part) > 3000:  # keep pronunciation analysis of huge paragraphs incremental
                    m = [x.end() for x in re.finditer(r"\w{4,}[.!?][\"”’)]*\s", part[:3000])] or [x.end() for x in re.finditer(r"\s", part[:3000])] or [3000]
                    part, para = part[:m[-1]], part[m[-1]:]
                try:
                    with self.lock: _, ts = self.g2p(british)(part)
                except Exception as e: raise TextError(type(e).__name__) from e
                ts = list(fit(ts, limit))
                while ts:
                    z = self.cut(ts, min(limit, 250) if quick and done == 1 else limit)
                    if quick and not done:
                        n = 0
                        for i, t in enumerate(ts[:z]):
                            n += len(t.phonemes or "") + bool(t.whitespace)
                            if n >= 40 and t.phonemes and t.phonemes in "!.?…": z = i + 1; break
                    ps, ts = join(ts[:z]), ts[z:]
                    if any(c.isalpha() for c in ps): done += 1; yield ps
