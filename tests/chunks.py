"""Text splitting: limits hold and nothing is dropped (no GPU needed)"""
import sys
sys.path.insert(0, "src"); import text; from text import Text, LIMIT, join
t, bad = Text(), 0
def ok(n, c, x=""):
    global bad; bad += not c; print("ok  " if c else "FAIL", n, x)
squash = lambda s: "".join(s.split())
P = "The workshop opened early that morning, and the smell of cut pine drifted out into the street. Inside, two carpenters were arguing quietly about the right way to join a table leg. "
for name, s in (("normal text", P * 6), ("one huge word", "a" * 3000), ("huge word in a sentence", "Before " + "b" * 900 + " after. The end."), ("long number", "9" * 60 + " is big."), ("no punctuation", "word " * 300)):
    want = squash("".join(join(t.g2p(False)(p)[1]) for p in [s]))
    for limit in (LIMIT, 127):
        for quick in (False, True):
            c = list(t.chunks(s, False, limit, quick)); got = squash("".join(c))
            ok(f"{name}, limit {limit}, quick={quick}", max(map(len, c)) <= limit and got == want, f"{len(c)} chunks, longest {max(map(len, c))}, {len(got)} of {len(want)} symbols")
E = getattr(text, "TextError", None)
try: list(t.chunks("9" * 400)); ok("unreadable number raises TextError", False)
except Exception as e: ok("unreadable number raises TextError", E is not None and isinstance(e, E), type(e).__name__)
ok("usable after an error", list(t.chunks("Hi there.")) != [])
print("failures:", bad); sys.exit(bad > 0)
