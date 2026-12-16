"""Optional postprocessor. Retain only copied mentions with available source occurrences."""
import json
from pathlib import Path
from prepare import read,dump,save,key
from score import evaluate,parse
from paired import paired,summary

def copied(sentence,raw):
    x=parse(raw)
    if x is None: return {'entities':[]}
    # Token boundaries from the source, including repeated spaces in the input.
    from collections import Counter
    counts=Counter()
    out=[]
    for e in x['entities']:
        text=e['text']
        start=0
        found=0
        while True:
            i=sentence.find(text,start)
            if i<0: break
            end=i+len(text)
            if (not i or sentence[i-1].isspace()) and (end==len(sentence) or sentence[end].isspace()):
                found+=1
            start=i+1
        if counts[text]<found:
            out.append(e)
            counts[text]+=1
    return {'entities':out}

def check(rows,raw):
    assert len(rows)==len(raw)
    original,bad,_,_=evaluate(rows,raw)
    out=[copied(r['sentence'],s) for r,s in zip(rows,raw)]
    guarded=evaluate(rows,[dump(x) for x in out])[0]
    return out,dict(original=summary(original)['micro'],guarded=summary(guarded)['micro'],
        invalid_raw=bad,delta=paired(guarded,original),tp_fp_fn_change=(guarded-original).sum(0)[-1].tolist())

if __name__=='__main__':
    fresh=read('fresh.jsonl')
    blocked={key(r['sentence']) for f in ['test','val','dataset/train'] for r in read(f+'.jsonl')}
    assert not blocked & {key(r['sentence']) for r in fresh}
    result={}
    for rows,name in [(fresh,'fresh_model'),(read('test.jsonl'),'base'),(read('test.jsonl'),'small'),(read('test.jsonl'),'main')]:
        if name=='fresh_model' and not Path(name+'.raw.jsonl').exists():
            print('No fresh validation generation available. Test-only analysis is retrospective.')
            continue
        out,result[name]=check(rows,read(name+'.raw.jsonl'))
        if name=='main': save('guarded.jsonl',out)
    Path('guard.json').write_text(json.dumps(result,indent=2))
    print(result)
