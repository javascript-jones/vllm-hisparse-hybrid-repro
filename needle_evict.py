# Needle survives a RAM restore: facts hidden in a 60k context must still be retrievable after eviction.
import json,time,random,urllib.request,concurrent.futures as cf,sys
import os; BASE=os.environ.get("BASE_URL","http://127.0.0.1:8000"); MODEL=os.environ.get("MODEL","qwen4-35b-a3b"); U=BASE+"/v1/chat/completions"; M=BASE+"/metrics"
W="river stone garden ledger county permit harvest meeting budget council zoning lantern orchard copper meadow signal".split()
def doc(n,seed,needles=()):
    r=random.Random(seed); ws=[r.choice(W)+str(r.randint(0,999)) for _ in range(n//3)]
    for frac,fact in needles: ws.insert(int(len(ws)*frac), fact)
    return " ".join(ws)
def hits():
    for l in urllib.request.urlopen(M,timeout=10).read().decode().splitlines():
        if l.startswith("vllm:external_prefix_cache_hits_total{"): return float(l.rsplit(" ",1)[1])
def ask(text,q):
    b=json.dumps({"model":MODEL,"max_tokens":60,"temperature":0,"chat_template_kwargs":{"reasoning_effort":"off"},
      "messages":[{"role":"user","content":text+"\n\n"+q}]}).encode()
    t=time.time(); d=json.load(urllib.request.urlopen(urllib.request.Request(U,b,{"content-type":"application/json"}),timeout=1800))
    return time.time()-t,d["choices"][0]["message"]["content"].strip().replace("\n"," ")
S=int(sys.argv[1]); facts=[(0.15,"NOTE: the vault code is 4417-ORCHID."),(0.5,"NOTE: the ferry leaves from Pier 29 at 6:40."),(0.85,"NOTE: the auditor's surname is Kowalczyk.")]
P=doc(60000,S,facts); Q="Answer from the notes in the text above: what is the vault code, which pier and time does the ferry leave, and what is the auditor's surname? Reply in one line."
t1,a1=ask(P,Q); print(f"fresh {t1:.1f}s: {a1}")
with cf.ThreadPoolExecutor(2) as ex: list(ex.map(lambda s: ask(doc(80000,s),"Say ok."),[S*100,S*100+1]))
h0=hits(); t2,a2=ask(P,Q); h1=hits()
print(f"after restore {t2:.1f}s (RAM hit tokens {h1-h0:.0f}): {a2}")
ok=lambda a: all(x in a for x in ("4417","ORCHID","29","6:40","Kowalczyk"))
print("fresh correct:",ok(a1)," restored correct:",ok(a2))
