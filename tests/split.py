import sys,json; mine=sys.argv[1]=="mine"
P=("The workshop opened early that morning, and the smell of cut pine drifted out into the street. Inside, two carpenters were arguing quietly about the right way to join a table leg. Neither of them noticed the rain until it began to drum against the tin roof. ")
X=[P*8,"word "*700,open("check/texts.txt").read(),"He paused (a long while: too long); then, slowly, \"I think so,\" he said -- and left. "*14]
if mine: sys.path.insert(0,"src"); from text import Text; t=Text(); r=[list(t.chunks(x)) for x in X]
else: from kokoro import KPipeline; p=KPipeline("a",repo_id="hexgrad/Kokoro-82M",model=False); r=[[q.phonemes for q in p(x)] for x in X]
json.dump(r,open(f"build/split-{sys.argv[1]}.json","w"))
