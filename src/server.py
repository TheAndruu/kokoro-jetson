"""OpenAI-compatible speech server for Kokoro on Jetson Orin."""
import heapq, io, itertools, json, logging, os, queue, re, select, shutil, signal, socket, struct, sys, tempfile, threading, time
from contextlib import contextmanager
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import numpy as np, soundfile as sf
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from kokoro import Kokoro
from text import Text, TextError, LIMIT
log = logging.getLogger("kokoro"); RATE = 24000
MAX_CHARS, MAX_REQUESTS = int(os.getenv("MAX_CHARS", 100000)), int(os.getenv("MAX_REQUESTS", 16))
TYPES = dict(mp3="audio/mpeg", opus="audio/ogg", flac="audio/flac", wav="audio/wav", pcm="audio/pcm")
ALIAS = dict(alloy="af_alloy", ash="am_michael", ballad="bm_lewis", coral="af_bella", echo="am_echo", fable="bm_fable", nova="af_nova", onyx="am_onyx", sage="af_sarah", shimmer="af_sky", verse="am_puck")
MODELS = ("kokoro", "tts-1", "tts-1-hd")

class Bad(Exception):
    def __init__(self, msg, code=400, param=None): super().__init__(msg); self.code, self.param = code, param

class Turns:
    """GPU lock that serves whoever will run out of audio to play first."""
    def __init__(self): self.q, self.c, self.busy, self.n = [], threading.Condition(), False, itertools.count()
    @contextmanager
    def turn(self, deadline, stop=None):
        """Gives True once it is this caller's turn, or False if stop is set first (call wake after setting it)."""
        me, gone = (deadline, next(self.n)), lambda: stop is not None and stop.is_set()
        with self.c:
            heapq.heappush(self.q, me); self.c.wait_for(lambda: gone() or (not self.busy and self.q[0] == me))
            mine = not gone(); self.q.remove(me); heapq.heapify(self.q)
            if mine: self.busy = True
            else: self.c.notify_all()
        try: yield mine
        finally:
            if mine:
                with self.c: self.busy = False; self.c.notify_all()
    def wake(self):
        with self.c: self.c.notify_all()

class Ahead:
    """Runs a generator in a background thread, at most one finished item ahead of the reader.
    Lets the GPU make the next piece while this one is encoded and sent. check is called while waiting and may raise to give up."""
    def __init__(self, items, stop, wake=lambda: None, check=lambda: None): self.items, self.stop, self.wake, self.check, self.q, self.t = items, stop, wake, check, queue.Queue(1), threading.Thread(target=self.work, daemon=True)
    def work(self):
        last = None  # None marks the end, an exception is re-raised by the reader
        try:
            for x in self.items:
                self.q.put(x)
                if self.stop.is_set(): return
        except BaseException as e: last = e
        if not self.stop.is_set(): self.q.put(last)
    def __iter__(self):
        while True:
            self.check()
            try: x = self.q.get(timeout=.5)
            except queue.Empty: continue
            if x is None: return
            if isinstance(x, BaseException): raise x
            yield x
    def __enter__(self): self.t.start(); return self
    def __exit__(self, *a):
        self.stop.set(); self.wake()
        while self.t.is_alive():  # emptying the queue releases a worker that is waiting to add to it
            try: self.q.get_nowait()
            except queue.Empty: pass
            self.t.join(.05)

class Sink(io.RawIOBase):
    """Collects encoder output for streaming. Late header rewrites are dropped because those bytes are already sent."""
    def __init__(self): self.pos = self.sent = 0; self.buf = bytearray()
    def writable(self): return True
    def seekable(self): return True
    def readable(self): return True
    def readinto(self, b): return 0
    def tell(self): return self.pos
    def seek(self, o, w=0): self.pos = o if w == 0 else (self.pos if w == 1 else self.sent + len(self.buf)) + o; return self.pos
    def write(self, b):
        b = bytes(b); i = self.pos - self.sent; skip = max(0, -i)
        if skip < len(b): i = max(i, 0); self.buf[i:i + len(b) - skip] = b[skip:]
        self.pos += len(b); return len(b)
    def take(self): d = bytes(self.buf); self.sent += len(d); self.buf.clear(); return d

# Constant bitrate, so players can work out the length of a stream
FILE = dict(wav=dict(format="WAV", subtype="PCM_16"), flac=dict(format="FLAC", subtype="PCM_16"), opus=dict(format="OGG", subtype="OPUS"), mp3=dict(format="MP3", subtype="MPEG_LAYER_III", bitrate_mode="CONSTANT", compression_level=0.4))

def mp3_placeholder(b):
    """Size of the empty length-header frame at the start, which cannot be filled in once streamed"""
    i = 4
    while i < len(b) and b[i] == 0: i += 1
    return i if i > 40 else 0

def encode(fmt, audio):
    """audio: iterator of float arrays -> iterator of bytes"""
    if fmt in ("pcm", "wav"):
        if fmt == "wav": yield b"RIFF" + struct.pack("<I", 0xFFFFFFFF) + b"WAVEfmt " + struct.pack("<IHHIIHH", 16, 1, 1, RATE, RATE * 2, 2, 16) + b"data" + struct.pack("<I", 0xFFFFFFFF)
        for a in audio: yield (np.clip(a, -1, 1) * 32767).astype("<i2").tobytes()
        return
    s = Sink(); f = sf.SoundFile(s, "w", RATE, 1, **FILE[fmt]); head = fmt == "mp3"
    try:
        for a in audio:
            a = np.clip(a, -1, 1)
            for i in range(0, len(a), RATE):
                f.write(a[i:i + RATE])
            if s.buf:
                b = s.take()
                if head: b, head = b[mp3_placeholder(b):], False
                if b: yield b
    finally: f.close()
    if s.buf: yield s.take()

def whole(fmt, audio):
    """Encode piece by piece into a file that moves to disk past 16 MB, so long requests do not fill memory"""
    f = tempfile.SpooledTemporaryFile(max_size=16 << 20)
    try:
        if fmt == "pcm":
            for b in encode(fmt, audio): f.write(b)
        else:
            with sf.SoundFile(f, "w", RATE, 1, **FILE[fmt]) as s:
                for a in audio:
                    for i in range(0, len(a), RATE): s.write(np.clip(a[i:i + RATE], -1, 1))
        return f
    except BaseException: f.close(); raise

class App:
    def __init__(self):
        self.k, self.text, self.gpu = Kokoro(), Text(), Turns(); self.slots = threading.BoundedSemaphore(MAX_REQUESTS)
        self.names = sorted(n[:-4] for n in os.listdir(self.k.dir) if n.endswith(".npy"))
        for _ in self.speak("Ready.", "af_heart", 1.0, False): pass
    def style(self, spec):
        """One voice, or a weighted mix such as af_bella(2)+af_sky(1)"""
        if not isinstance(spec, str) or len(spec) > 300: raise Bad("voice must be a string", param="voice")
        parts = []
        for p in spec.split("+"):
            m = re.fullmatch(r"\s*(\w+)\s*(?:\((\d*\.?\d+)\))?\s*", p); n = m and ALIAS.get(m[1], m[1])
            if n not in self.names: raise Bad(f"Unknown voice {p.strip()[:40]!r}. See /v1/audio/voices", param="voice")
            if (w := float(m[2] or 1)) > 0: parts.append((w, n))
        total = sum(w for w, _ in parts)
        if total <= 0: raise Bad("Voice weights must add up to more than 0", param="voice")
        return sum(w / total * self.k.voice(n) for w, n in parts), parts[0][1][0] == "b"  # the first voice used sets the accent
    def speak(self, text, voice, speed, quick, stop=None):
        runs_out = time.monotonic()
        style, british = voice if isinstance(voice, tuple) else self.style(voice)
        for ps in self.text.chunks(text, british, int(LIMIT * min(1, speed)), quick):
            ids = [0] + [self.k.vocab[c] for c in ps if c in self.k.vocab] + [0]
            if len(ids) < 3: continue
            with self.gpu.turn(runs_out, stop) as mine:
                if not mine: return
                a = self.k.run(ids, style[len(ps) - 1], speed, seed=int.from_bytes(os.urandom(4), "little"))
            if not np.isfinite(a).all(): raise RuntimeError("engine produced invalid audio")
            runs_out += len(a) / RATE; yield a

class Handler(BaseHTTPRequestHandler):
    protocol_version, server_version, sys_version, timeout = "HTTP/1.1", "kokoro-jetson", "", 60
    app = None
    def log_message(self, *a): pass
    def reply(self, code, body, ctype="application/json"):
        b = body if isinstance(body, bytes) else json.dumps(body).encode()
        self.send_response(code); self.send_header("Content-Type", ctype); self.send_header("Content-Length", str(len(b)))
        if self.close_connection: self.send_header("Connection", "close")
        self.end_headers(); self.wfile.write(b)
    def fail(self, msg, code, param=None):
        self.reply(code, {"error": {"message": msg, "type": "invalid_request_error" if code < 500 else "server_error", "param": param, "code": None}})
    def do_GET(self):
        p = self.path.split("?")[0].rstrip("/"); model = lambda i: dict(id=i, object="model", created=1735689600, owned_by="kokoro")
        if p == "/health": self.reply(200, dict(status="healthy"))
        elif p == "/v1/models": self.reply(200, dict(object="list", data=[model(i) for i in MODELS]))
        elif p.startswith("/v1/models/") and p[11:] in MODELS: self.reply(200, model(p[11:]))
        elif p == "/v1/audio/voices": self.reply(200, dict(voices=self.app.names))
        else: self.fail("Not found", 404)
    def connected(self):
        """Raises if the client has hung up"""
        p = select.poll(); p.register(self.connection, select.POLLIN)
        if p.poll(0) and not self.connection.recv(1, socket.MSG_PEEK): raise ConnectionResetError
    def do_POST(self):
        t0, slot = time.time(), False
        try:
            n = self.headers.get("Content-Length", "").strip(); self.close_connection, keep = True, self.close_connection
            if not n: raise Bad("Content-Length is required", 411)
            if not re.fullmatch("[0-9]+", n): raise Bad("Content-Length is not valid")
            if len(n) > 15 or int(n) > 12 * MAX_CHARS + 65536: raise Bad("Request is too large", 413)  # JSON can spell one character with 12 bytes
            self.close_connection = keep; raw = self.rfile.read(int(n))
            if self.path.split("?")[0].rstrip("/") != "/v1/audio/speech": raise Bad("Not found", 404)
            try: q = json.loads(raw)
            except ValueError: raise Bad("Body is not valid JSON")
            if not isinstance(q, dict): raise Bad("Body must be a JSON object")
            opt = lambda k, d=None: d if q.get(k) in (None, "") else q[k]  # null and "" mean not given
            text, fmt, speed = q.get("input"), opt("response_format", "mp3"), opt("speed", 1.0)
            if opt("model", "kokoro") not in MODELS: raise Bad("Unknown model. See /v1/models", 404, "model")
            if not isinstance(text, str) or not text.strip(): raise Bad("input must be non-empty text", param="input")
            if len(text) > MAX_CHARS: raise Bad(f"input is longer than {MAX_CHARS} characters", param="input")
            if re.search("[\ud800-\udfff]", text): raise Bad("input contains broken characters", param="input")
            if not isinstance(fmt, str) or fmt not in TYPES: raise Bad(f"response_format must be one of {', '.join(TYPES)}", param="response_format")
            if isinstance(speed, bool) or not isinstance(speed, (int, float)) or not .25 <= speed <= 4: raise Bad("speed must be between 0.25 and 4", param="speed")
            if opt("stream_format", "audio") != "audio": raise Bad("Only stream_format 'audio' is supported", param="stream_format")
            voice = opt("voice", "af_heart"); voice = self.app.style(voice.get("id") if isinstance(voice, dict) else voice)
            stream = opt("stream")
            if not isinstance(stream, (bool, type(None))): raise Bad("stream must be true or false", param="stream")
            stream = fmt != "flac" and (fmt != "wav" if stream is None else stream)  # FLAC needs its length up front
            slot = self.app.slots.acquire(blocking=False)
            if not slot: raise Bad("Server is busy, try again shortly", 503)
            secs, stop = [0.0], threading.Event()
            def audio():
                for a in self.app.speak(text, voice, float(speed), stream, stop): secs[0] += len(a) / RATE; yield a
            with Ahead(audio(), stop, self.app.gpu.wake, self.connected) as ahead:
                pieces = iter(ahead); a = next(pieces, None)  # wait for real audio, so early errors still get a proper status
                if a is None: raise Bad("input has nothing to say", param="input")
                pieces = itertools.chain([a], pieces)
                if stream: first = self.stream(encode(fmt, pieces), fmt, t0)
                else:
                    with whole(fmt, pieces) as f:
                        size = f.seek(0, 2); f.seek(0); self.started = True; first = time.time() - t0
                        self.send_response(200); self.send_header("Content-Type", TYPES[fmt]); self.send_header("Content-Length", str(size)); self.end_headers()
                        shutil.copyfileobj(f, self.wfile, 1 << 20)
            log.info("%d chars, %s, %.1fs audio, first byte %.2fs, done %.2fs", len(text), fmt, secs[0], first, time.time() - t0)
        except Bad as e: self.fail(str(e), e.code, e.param)
        except TextError as e:
            log.warning("text could not be read: %s", e)
            if getattr(self, "started", False): self.close_connection = True  # too late for an error, so end the response unfinished
            else: self.fail("input contains text that cannot be read aloud", 400, "input")
        except (BrokenPipeError, ConnectionResetError, TimeoutError): self.close_connection = True; log.info("client went away")
        except Exception:
            log.exception("speech failed"); self.close_connection = True
            if not getattr(self, "started", False): self.fail("Speech generation failed", 500)
        finally:
            self.started = False
            if slot: self.app.slots.release()
    def stream(self, parts, fmt, t0):
        self.started = True; first = time.time() - t0; old = self.request_version == "HTTP/1.0"; self.send_response(200); self.send_header("Content-Type", TYPES[fmt])
        if old: self.close_connection = True
        else: self.send_header("Transfer-Encoding", "chunked")
        self.end_headers(); put = (lambda b: self.wfile.write(b)) if old else (lambda b: self.wfile.write(b"%x\r\n%b\r\n" % (len(b), b)))
        for b in parts:
            if b: put(b)  # an empty chunk would end the response
        if not old: self.wfile.write(b"0\r\n\r\n")
        return first

class Server(ThreadingHTTPServer): daemon_threads, request_queue_size = True, 64
def main():
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s"); logging.getLogger("phonemizer").setLevel(logging.ERROR)
    t = time.time(); Handler.app = App(); host, port = os.getenv("HOST", "127.0.0.1"), int(os.getenv("PORT", 8880)); s = Server((host, port), Handler)
    signal.signal(signal.SIGTERM, lambda *a: threading.Thread(target=s.shutdown).start())
    log.info("ready on %s:%d in %.1fs, GPU memory %d MiB", host, port, time.time() - t, Handler.app.k.L.kokoro_gpu_bytes(Handler.app.k.h) >> 20)
    try: s.serve_forever()
    except KeyboardInterrupt: pass
if __name__ == "__main__": main()
