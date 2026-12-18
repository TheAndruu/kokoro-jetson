"""End-to-end checks against a running server: python tests/api.py http://127.0.0.1:18881"""
import sys,json,io,time,threading,socket,urllib.request,urllib.error,numpy as np,soundfile as sf
U=sys.argv[1]; bad=0
def req(path,body=None,raw=None):
    d=raw if raw is not None else (json.dumps(body).encode() if body is not None else None)
    try:
        with urllib.request.urlopen(urllib.request.Request(U+path,d,{"Content-Type":"application/json"}),timeout=120) as r: return r.status,r.headers,r.read()
    except urllib.error.HTTPError as e: return e.code,e.headers,e.read()
def ok(n,c,x=""):
    global bad; bad+=not c; print("ok  " if c else "FAIL",n,x,flush=True)
S="Hello there. This is a test of the Jetson speech server, and it should sound natural."
for p in ("/health","/v1/models","/v1/models/kokoro","/v1/audio/voices"): s,h,b=req(p); ok(p,s==200,b[:70])
lens={}
for f in ("mp3","opus","flac","wav","pcm"):
    for st in (None,True,False):
        q=dict(model="kokoro",input=S,voice="af_heart",response_format=f); q.update({} if st is None else dict(stream=st)); s,h,b=req("/v1/audio/speech",q)
        try: x=np.frombuffer(b,"<i2")/32768 if f=="pcm" else (np.frombuffer(b[44:],"<i2")/32768 if f=="wav" and st else sf.read(io.BytesIO(b))[0]); d=len(x)/24000; lens.setdefault("d",d); ok(f"{f} stream={st}",s==200 and abs(d-lens["d"])<.15 and .02<x.std()<.3,f"{h['Content-Type']} {len(b)//1024}KB {d:.2f}s")
        except Exception as e: ok(f"{f} stream={st}",False,repr(e))
def dur(t,**k): s,h,b=req("/v1/audio/speech",dict(input=t,response_format="pcm",**k)); return s,len(b)/48000
for n,k in (("default voice",{}),("OpenAI voice name",dict(voice="nova",model="tts-1")),("British",dict(voice="bf_emma")),("mix",dict(voice="af_bella(2)+af_sky(1)")),("speed 2",dict(speed=2)),("speed 0.25",dict(speed=.25))): s,d=dur(S,**k); ok(n,s==200 and d>1,f"{d:.1f}s")
for n,k,c in (("empty",dict(input=" "),400),("no input",{},400),("bad voice",dict(input=S,voice="../../etc"),400),("bad format",dict(input=S,response_format="aac"),400),("list format",dict(input=S,response_format=["mp3"]),400),("object format",dict(input=S,response_format={"a":1}),400),("bad speed",dict(input=S,speed=9),400),("nan speed",dict(input=S,speed=float("nan")),400),("bad model",dict(input=S,model="x"),404),("too long",dict(input="a "*60000),400),("list voice",dict(input=S,voice=["a"]),400),("only punctuation",dict(input="... !"),400),("zero weights",dict(input=S,voice="af_sky(0)"),400)):
    s,h,b=req("/v1/audio/speech",k); ok("reject "+n,s==c and b"error" in b,f"{s} {json.loads(b)['error']['message'][:60]}")
for f in ("mp3","opus","flac","wav","pcm"):
    for st in (True,False): s,_,b=req("/v1/audio/speech",dict(input="... !",response_format=f,stream=st)); ok(f"nothing to say, {f} stream={st}",s==400,s)
s,_,b=req("/v1/audio/speech",raw=b"{nope"); ok("reject bad JSON",s==400); s,_,_=req("/v1/nothing",{}); ok("404",s==404)
P=("The workshop opened early that morning, and the smell of cut pine drifted out into the street. Inside, two carpenters were arguing quietly about the right way to join a table leg. Neither of them noticed the rain until it began to drum against the tin roof. ")
s,d=dur(P*8); ok("2 minute text",s==200 and 110<d<135,f"{d:.1f}s"); s,d=dur("word "*700); ok("no punctuation",s==200 and d>150,f"{d:.1f}s"); s,d=dur("line one\n\nline two\nline three"); ok("line breaks",s==200 and d>1.5,f"{d:.1f}s")
c=socket.create_connection((U.split("//")[1].split(":")[0],int(U.rsplit(":",1)[1]))); q=json.dumps(dict(input=P*8,response_format="pcm")).encode(); c.sendall(b"POST /v1/audio/speech HTTP/1.1\r\nHost: x\r\nContent-Length: %d\r\n\r\n"%len(q)+q); c.recv(1000); c.close(); t=time.time(); s,d=dur("Still here."); ok("survives disconnect",s==200 and time.time()-t<6,f"{time.time()-t:.1f}s")
R=[]; T=[threading.Thread(target=lambda:R.append(dur(S))) for _ in range(6)]; [t.start() for t in T]; [t.join() for t in T]; ok("6 at once",len(R)==6 and all(r[0]==200 and 4<r[1]<9 for r in R))
print("failures:",bad); sys.exit(bad>0)
