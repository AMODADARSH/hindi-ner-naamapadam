import json, sys, unicodedata
from collections import Counter
from pathlib import Path
import numpy as np
from prepare import read,save,TYPES

def unique(items):
    if len(dict(items))!=len(items): raise ValueError
    return dict(items)

def parse(s):
    try:
        x=json.loads(s,object_pairs_hook=unique)
        if type(x)!=dict or set(x)!={'entities'} or type(x['entities'])!=list: return None
        for e in x['entities']:
            if type(e)!=dict or set(e)!={'text','type'} or e['type'] not in TYPES: return None
            if type(e['text'])!=str or not e['text'].strip(): return None
            e['text'].encode()
        return x
    except (ValueError,RecursionError):
        return None

def bag(x):
    return Counter((e['type'],unicodedata.normalize('NFC',e['text'])) for e in x['entities'])

def evaluate(rows,raw):
    assert len(rows)==len(raw)>0
    stats,errors,outputs=[],[],[]
    invalid=0
    for row,s in zip(rows,raw):
        x=parse(s)
        invalid+=x is None
        outputs.append(x or {'entities':[]})
        g,p=bag(row['output']),bag(outputs[-1])
        parts=[p&g,p-g,g-p]
        stats.append([[sum(n for (k,_),n in c.items() if k==t or t=='micro')
                       for c in parts] for t in (*TYPES,'micro')])
        if g!=p or x is None:
            errors.append(dict(**row,raw=s,invalid=x is None,extra=list((p-g).elements()),
                               missing=list((g-p).elements())))
    return np.array(stats),invalid,errors,outputs

def metrics(a):
    t,f,m=np.moveaxis(a,-1,0)
    return np.stack([t/np.maximum(1,t+f),t/np.maximum(1,t+m),
                     2*t/np.maximum(1,2*t+f+m)],axis=-1)

def report(names):
    rows=read('test.jsonl')
    indices=np.random.default_rng(123).integers(len(rows),size=(2000,len(rows)))
    table=['| Run | Type | Precision | Recall | F1 | 95% CI for F1 |',
           '|---|---|---:|---:|---:|---:|']
    notes=[]
    small=None
    for name in names:
        raw=read(name+'.raw.jsonl')
        a,bad,errors,preds=evaluate(rows,raw)
        boot=np.concatenate([metrics(a[ix].sum(1))[:,:,2] for ix in np.array_split(indices,40)])
        point=metrics(a.sum(0))
        for j,k in enumerate((*TYPES,'micro')):
            p,r,f=point[j]
            l,h=np.percentile(boot[:,j],[2.5,97.5])
            table.append(f'| {name} | {k} | {p:.4f} | {r:.4f} | {f:.4f} | {l:.4f}–{h:.4f} |')
        notes.append(f'{name} produced {bad}/{len(rows)} invalid answers ({bad/len(rows):.2%}).')
        if name==names[0]:
            base,ref=boot,point[-1,-1]
        else:
            l,h=np.percentile(boot[:,-1]-base[:,-1],[2.5,97.5])
            verdict='clear gain' if l>0 else 'clear decline' if h<0 else 'difference inconclusive'
            notes.append(f'Paired micro F1 change against {names[0]} was {point[-1,-1]-ref:+.4f} '
                         f'(95% interval {l:+.4f} to {h:+.4f}, {verdict}).')
        if name=='small':
            small=(boot[:,-1].copy(),point[-1,-1])
        if name=='main':
            if small is not None:
                l,h=np.percentile(boot[:,-1]-small[0],[2.5,97.5])
                notes.append(f'Main minus small micro F1 was {point[-1,-1]-small[1]:+.4f} '
                             f'(paired 95% interval {l:+.4f} to {h:+.4f}).')
            save('predictions.jsonl',preds)
            save('mistakes.jsonl',errors)
            rng=np.random.default_rng(42)
            actual=[e for e in errors if e['extra'] or e['missing']]
            rng.shuffle(actual)
            save('review.jsonl',actual[:30])
    result='\n'.join(table)+'\n\n'+'\n\n'.join(notes)
    Path('results.md').write_text(result,encoding='utf8')
    print(result)

if __name__=='__main__':
    report(sys.argv[1:] or ['base','small','main'])
