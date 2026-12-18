"""Background generation: order, limit, errors and early exit"""
import sys, threading, time
sys.path.insert(0, "src"); from server import Ahead, App, Turns
def ok(n, c): print("ok  " if c else "FAIL", n); assert c
made = []
def gen(n, err=None):
    for i in range(n): made.append(i); yield i
    if err: raise err
with Ahead(gen(50), threading.Event()) as a: ok("order", list(a) == list(range(50)))
with Ahead(gen(0), threading.Event()) as a: ok("empty", list(a) == [])
made.clear()
with Ahead(gen(50), threading.Event()) as a:
    it = iter(a); next(it); time.sleep(.3); ok("slow reader: 1 read, 1 waiting, 1 in hand", len(made) == 3); t = time.time()
ok("leaving early stops the worker", not a.t.is_alive() and time.time() - t < .5 and len(made) <= 5)
got = []
try:
    with Ahead(gen(3, ValueError("x")), threading.Event()) as a:
        for x in a: got.append(x)
    ok("error reaches reader", False)
except ValueError: ok("error reaches reader after earlier items", got == [0, 1, 2] and not a.t.is_alive())
try:
    with Ahead(gen(50), threading.Event()) as a: next(iter(a)); raise BrokenPipeError
except BrokenPipeError: ok("disconnect stops the worker", not a.t.is_alive())
gpu, stop, n = Turns(), threading.Event(), [0]
def waits():
    yield 1
    with gpu.turn(time.monotonic() + 60, stop) as mine:  # plenty of audio left, so everyone else goes first
        n[0] += mine
def busy():
    for _ in range(10):
        with gpu.turn(time.monotonic()): time.sleep(.1)
T = [threading.Thread(target=busy) for _ in range(2)]; [t.start() for t in T]
with Ahead(waits(), stop, gpu.wake) as a: next(iter(a)); time.sleep(.3); t = time.time()
ok("leaving while queued for the GPU frees the request at once", time.time() - t < .15 and n[0] == 0); [t.join() for t in T]
with gpu.turn(0) as mine: ok("GPU still usable afterwards", mine and not gpu.q)
order = []
def job(d):
    with gpu.turn(d): order.append(d)
with gpu.turn(0): T = [threading.Thread(target=job, args=(d,)) for d in (3, 1, 2)]; [t.start() for t in T]; time.sleep(.1)
[t.join() for t in T]; ok("soonest to run out goes first", order == [1, 2, 3])
def gone(): raise ConnectionResetError
def never(): stop2.wait(9); yield 1
stop2, t = threading.Event(), time.time()
try:
    with Ahead(never(), stop2, check=gone) as a: next(iter(a))
    ok("hang-up noticed while waiting", False)
except ConnectionResetError: ok("hang-up noticed while waiting", time.time() - t < 2)
app = App.__new__(App); app.names = ["af_bella", "bf_emma"]; app.k = type("K", (), dict(voice=lambda s, n: dict(af_bella=1.0, bf_emma=3.0)[n]))()
ok("voice mixes", [app.style(v) for v in ("af_bella(0)+bf_emma(1)", "af_bella+bf_emma", "bf_emma(3)+af_bella(1)", "af_bella(" + "9" * 200 + ")")] == [(3, True), (2, False), (2.5, True), (1, False)])
ok("no threads left", threading.active_count() == 1)
