# Exact swap test for the toy model: greedy tokens + top logprobs must match a fresh run after a restore from RAM.
import json,time,random,sys,urllib.request,concurrent.futures as cf,os
BASE=os.environ.get("BASE_URL","http://127.0.0.1:8000"); MODEL=os.environ.get("MODEL","qwen4-toy")
U=f"{BASE}/v1/chat/completions"; M=f"{BASE}/metrics"
W="river stone garden ledger county permit harvest meeting budget council zoning lantern orchard copper meadow signal".split()
def doc(n,seed):
    r=random.Random(seed); return " ".join(r.choice(W)+str(r.randint(0,999)) for _ in range(n//3))
def met(keys=("external_prefix_cache_hits_total","prefix_cache_hits_total","kv_offload_load_bytes_total")):
    out={}
    for l in urllib.request.urlopen(M,timeout=10).read().decode().splitlines():
        for k in keys:
            if l.startswith("vllm:"+k+"{"): out[k]=out.get(k,0)+float(l.rsplit(" ",1)[1])
    return out
def ask(text,mt):
    b=json.dumps({"model":MODEL,"max_tokens":mt,"temperature":0,"logprobs":True,"top_logprobs":3,"ignore_eos":True,
      "chat_template_kwargs":{"reasoning_effort":"off"},"messages":[{"role":"user","content":text}]}).encode()
    t=time.time(); d=json.load(urllib.request.urlopen(urllib.request.Request(U,b,{"content-type":"application/json"}),timeout=1800))
    lp=d["choices"][0]["logprobs"]["content"]
    return time.time()-t,[(x["token"],round(x["logprob"],3)) for x in lp]
def cmp(a,b):
    same=sum(1 for x,y in zip(a,b) if x[0]==y[0]); dl=max((abs(x[1]-y[1]) for x,y in zip(a,b) if x[0]==y[0]),default=0)
    return f"tokens equal {same}/{len(a)}, max logprob diff {dl:.3f}"
S=int(sys.argv[1]) if len(sys.argv)>1 else 1; N=int(sys.argv[2]) if len(sys.argv)>2 else 4; L=int(sys.argv[3]) if len(sys.argv)>3 else 60000
P0=doc(L,S)
t1,o1=ask(P0,32); print(f"first read {L//1000}k: {t1:.1f}s",flush=True)
t2,o2=ask(P0,32); print(f"repeat (GPU hit): {t2:.2f}s  vs first: {cmp(o1,o2)}",flush=True)
with cf.ThreadPoolExecutor(2) as ex: list(ex.map(lambda s: ask(doc(80000,s),1),[S*100+i for i in range(N)]))
m1=met(); t3,o3=ask(P0,32); m2=met()
print(f"after {N}x80k flood: {t3:.2f}s  vs first: {cmp(o1,o3)}")
print({k:m2.get(k,0)-m1.get(k,0) for k in m2})
