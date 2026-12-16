"""Secondary format check only. Never modifies submitted predictions."""
import re,sys
from prepare import read
from score import metrics,evaluate,parse

def unwrap(s):
    match=re.fullmatch(r'\s*\x60{3}(?:json)?\s*(.*?)\s*\x60{3}\s*',s,re.S|re.I)
    return match[1] if match else s

rows=read('test.jsonl')
for name in sys.argv[1:] or ['base','small','main']:
    raw=read(name+'.raw.jsonl')
    a,invalid,_,_=evaluate(rows,raw)
    b,remaining,_,_=evaluate(rows,list(map(unwrap,raw)))
    valid=[i for i,s in enumerate(raw) if parse(s)!=None]
    print(name,'strict TP/FP/FN',a.sum(0)[-1],'valid only F1',metrics(a[valid].sum(0))[-1,2],
          'recovered by unwrapping',invalid-remaining,'unwrapped F1',metrics(b.sum(0))[-1,2],
          'remaining invalid',remaining)

