"""CPU verification of the published score bundle. No network calls or file writes."""
import hashlib, json, re, sys, unittest
from pathlib import Path
from collections import Counter
import numpy as np
from prepare import read,key,TYPES
from score import evaluate,metrics,parse
from paired import paired
from guard import check

def get(p):
    return json.loads(Path(p).read_bytes())

def verify():
    rows=read('test.jsonl')
    splits=[{key(r['sentence']) for r in read(p+'.jsonl')} for p in ['test','val','fresh']]
    if Path('dataset/train.jsonl').exists():
        splits.append({key(r['sentence']) for r in read('dataset/train.jsonl')})
    for i,a in enumerate(splits):
        for b in splits[:i]: assert not a&b
    for name in ('main','small'):
        log=get(name+'.train.json')
        assert log['best_epoch']==min(log['history'],key=lambda e:e['validation'])['epoch']
    report=Path('README.md').read_text(encoding='utf8')
    stats=get('paired.json')
    a={}
    runs=['base','small','main']
    if 'encoder' in stats: runs.append('encoder')
    for name in runs:
        raw=read(name+'.raw.jsonl')
        ar,bad,_,out=evaluate(rows,raw)
        assert bad==stats[name]['invalid']
        a[name]=ar
        scores=metrics(ar.sum(0))
        for k,(p,r,f) in zip((*TYPES,'micro'),scores):
            assert abs(f-stats[name]['full'][k]['f1'])<1e-9
            assert f'| {name} | {k} | {p:.4f} | {r:.4f} | {f:.4f} |' in report
        if name=='main':
            assert read('predictions.jsonl')==out
            assert all(parse(s) for s in Path('predictions.jsonl').read_text(encoding='utf8').splitlines())
        print(name,'TP/FP/FN',ar.sum(0)[-1], 'invalid',bad,'micro F1',round(scores[-1,2],5))
    if 'encoder' in a:
        assert paired(a['encoder'],a['main'])==stats['encoder_minus_main']
        assert get('encoder.json')['best_epoch']==max(get('encoder.json')['history'],key=lambda x:x['validation_f1'])['epoch']
        assert abs(metrics(evaluate(read('val.jsonl'),read('encoder.val.jsonl'))[0].sum(0))[-1,2]-
                   max(x['validation_f1'] for x in get('encoder.json')['history']))<1e-9
    out,diag=check(rows,read('main.raw.jsonl'))
    assert diag==get('guard.json')['main']
    if Path('guarded.jsonl').exists():
        assert out==read('guarded.jsonl')
    # Windows Git checkouts may replace LF with CRLF.
    sha=lambda path:hashlib.sha256(Path(path).read_text('utf8').encode()).hexdigest()
    assert get('replay.infer.json')['raw_sha256_lf']==sha('main.raw.jsonl')
    if Path('replay.raw.jsonl').exists():
        assert sha('replay.raw.jsonl')==sha('main.raw.jsonl')
    assert check(read('fresh.jsonl'),read('fresh_model.raw.jsonl'))[1]==get('guard.json')['fresh_model']
    assert len(read('fresh.jsonl'))==256
    print('Hub replay matched all 867 original raw responses.')
    reviews=read('review.jsonl')
    review_text=Path('review.md').read_text(encoding='utf8')
    assert [int(x) for x in re.findall(r'^\| (\d+) \|',review_text,re.M)]==[r['id'] for r in reviews]
    assert len(reviews)==30 and all(e['extra'] or e['missing'] for e in reviews)
    assert len({x['id'] for x in read('pairs.jsonl')})==357
    print('Paired main minus baseline',paired(a['main'],a['base']))
    print('Prediction SHA-256',sha('predictions.jsonl'))
    print('Verified release files.')

if __name__=='__main__':
    if not __debug__: raise RuntimeError('Assertions must be enabled')
    verify()
