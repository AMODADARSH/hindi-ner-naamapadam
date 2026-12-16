"""Post-training annotation audit. Does not enter any training or selection code."""
import json, sys, zipfile, hashlib
from pathlib import Path
import numpy as np
from prepare import REV,SHA,read,convert,reason,key,dump,save,TYPES
from score import bag,evaluate,metrics,parse

def f1(a):
    return metrics(a.sum(axis=-3))[..., -1, 2]

def ci(x):
    return [round(float(t),5) for t in np.percentile(x,[2.5,97.5])]

def paired(a,b):
    idx=np.random.default_rng(123).integers(len(a),size=(2000,len(a)))
    changes=np.concatenate([f1(a[ix])-f1(b[ix]) for ix in np.array_split(idx,40)])
    return dict(delta=float(f1(a)-f1(b)),interval=ci(changes))

def summary(a):
    return {k:dict(zip(['precision','recall','f1'],map(float,p))) for k,p in
            zip([*TYPES,'micro'],metrics(a.sum(0)))}

def audit(path):
    if not path:
        from huggingface_hub import hf_hub_download
        path=hf_hub_download('ai4bharat/naamapadam','data/hi_IndicNER_v1.0.zip',
                             repo_type='dataset',revision=REV)
    assert hashlib.sha256(Path(path).read_bytes()).hexdigest()==SHA
    z=zipfile.ZipFile(path)
    test=read('test.jsonl')
    excluded={key(x['sentence']) for p in ['val','dataset/train','fresh'] for x in read(p+'.jsonl')}
    index={key(x['sentence']):x for x in test}
    pairs=[]
    for i,r in enumerate(map(json.loads,z.open('hi_val.json'))):
        w=r['words']
        s=' '.join(w)
        k=key(s)
        if k not in index: continue
        row=index[k]
        assert k not in excluded and row['sentence']==s
        y,bad=convert(w,r['ner'])
        pairs.append(dict(id=row['id'],validation_id=i,projected=y,rule=reason(w,y,bad)))
    assert len(pairs)==len({p['id'] for p in pairs})==357
    pairs.sort(key=lambda p:p['id'])
    save('pairs.jsonl',pairs)
    gold=[test[p['id']] for p in pairs]
    proxy=[dict(id=p['id'],output=p['projected']) for p in pairs]
    a=evaluate(gold,[dump(p['output']) for p in proxy])[0]
    mismatch=a[:,-1,1:].sum(1)>0
    stats=dict(n=len(a),disagree=int(mismatch.sum()),projected_vs_human=summary(a))
    for k in ['eligible','rejected']:
        mask=np.array([(p['rule']=='eligible')==(k=='eligible') for p in pairs])
        stats[k]=dict(rows=int(mask.sum()),disagree=int(mismatch[mask].sum()))
    full={}
    for name in ['base','small','main','encoder']:
        if not Path(name+'.raw.jsonl').exists(): continue
        responses=read(name+'.raw.jsonl')
        av,invalid,errors,pred=evaluate(test,responses)
        raw=[responses[p['id']] for p in pairs]
        manual=evaluate(gold,raw)[0]
        machine=evaluate(proxy,raw)[0]
        full[name]=av
        stats[name]=dict(human=float(f1(manual)),projected=float(f1(machine)),
            human_minus_projected=paired(manual,machine),full=summary(av),invalid=invalid,
            absent_spans=sum(e['text'] not in r['sentence'] for r,y in zip(test,pred) for e in y['entities']))
    if 'encoder' in full:
        stats['encoder_minus_main']=paired(full['encoder'],full['main'])
        stats['speed_ratio']=json.loads(Path('main.infer.json').read_text())['seconds']/json.loads(
            Path('encoder.json').read_text())['test_seconds']
    Path('paired.json').write_text(json.dumps(stats,indent=2))
    print(json.dumps(stats,indent=2))

if __name__=='__main__':
    audit(sys.argv[1] if len(sys.argv)>1 else None)
