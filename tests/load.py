"""Same load for any server: load.py URL BASE_MIB OUT.wav [british]"""
import json,re,sys,threading,time,statistics as st,urllib.request
U,base,out=sys.argv[1],float(sys.argv[2]),sys.argv[3]
A=lambda:int(re.search(r"MemAvailable:\s+(\d+)",open("/proc/meminfo").read())[1])/1024
S="The quick brown fox jumps over the lazy dog near the river bank."
P=("The workshop opened early that morning, and the smell of cut pine drifted out into the street. "
   "Inside, two carpenters were arguing quietly about the right way to join a table leg. "
   "Neither of them noticed the rain until it began to drum against the tin roof. ")
def go(t,fmt="pcm",voice="af_heart",stream=True):
    r=urllib.request.Request(U+"/v1/audio/speech",json.dumps(dict(model="kokoro",input=t,voice=voice,response_format=fmt,stream=stream)).encode(),{"Content-Type":"application/json"})
    a=time.perf_counter();f=None;b=b"";gap=0
    with urllib.request.urlopen(r,timeout=300) as h:
        while c:=h.read1(65536):
            n=time.perf_counter()-a
            if f is None: f=n
            else: gap=max(gap,n-f-len(b)/48000)
            b+=c
    return f,time.perf_counter()-a,len(b)/48000,gap,b
print(f"idle {base-A():.0f} MiB"); low=A(); run=True
def w():
    global low
    while run: low=min(low,A()); time.sleep(.02)
th=threading.Thread(target=w); th.start()
try:
    for n,t,reps in (("sentence",S,5),("paragraph",P,5),("long",P*8,2)):
        go(t)
        for u in (1,2,3) if n!="sentence" else (1,):
            R=[]
            for _ in range(reps):
                T=[threading.Thread(target=lambda:R.append(go(t))) for _ in range(u)]; [x.start() for x in T]; [x.join() for x in T]
            assert len(R)==u*reps,"failed requests"
            print(f"{n:9} users {u}: first audio {st.median(r[0] for r in R):.2f}s worst {max(r[0] for r in R):.2f}s | done {st.median(r[1] for r in R):.2f}s | audio {R[0][2]:.1f}s | worst gap {max(r[3] for r in R):.2f}s",flush=True)
finally: run=False; th.join()
print(f"PEAK {base-low:.0f} MiB, loaded idle {base-A():.0f} MiB"); open(out,"wb").write(go(P,"wav",stream=False)[4])
if len(sys.argv)>4: b=A(); go(P,voice="bf_emma"); print(f"first British request added {b-A():.0f} MiB")
