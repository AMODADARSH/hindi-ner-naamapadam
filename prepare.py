import hashlib, json, random, sys, unicodedata, zipfile
from pathlib import Path
from collections import Counter
from itertools import combinations

REV = '9d4f21ac57d11ed4f9ea64854fdc9f5618e61acc'
SHA = '051cd8313d55204a84c2e5535147438a8314867c6a772cb45d9f64cb5768fe32'
MODEL = 'Qwen/Qwen2.5-0.5B-Instruct'
VERSION = '7ae557604adf67be50417f59c2c2f167def9a775'
TYPES = ('PER','ORG','LOC')

def dump(x):
    return json.dumps(x, ensure_ascii=False, separators=(',',':'))

def save(path, rows):
    with open(path,'w',encoding='utf8',newline='\n') as f:
        for row in rows:
            print(dump(row),file=f)

def read(path):
    with open(path,encoding='utf8') as f:
        return [json.loads(line) for line in f]

def key(s):
    s = unicodedata.normalize('NFKC',s).casefold()
    return hashlib.sha256(''.join(c for c in s if not c.isspace() and
        unicodedata.category(c) != 'Cf').encode()).digest()

def convert(w,t):
    assert len(w)==len(t)
    out, bad, prev = [], False, None
    for word, tag in zip(w,t):
        if tag=='O':
            prev=None
            continue
        p,k=tag.split('-')
        assert p in ('B','I') and k in TYPES
        if p=='I' and prev==k:
            out[-1]['text']+=' '+word
        else:
            bad |= p=='I'
            out.append(dict(text=word,type=k))
        prev=k
    return {'entities':out}, bad

def reason(w, y, bad):
    if bad: return 'orphan I'
    if not 3<=len(w)<=48: return 'outside 3–48 words'
    if not any('\u0900'<=c<='\u097f' for c in ''.join(w)): return 'no Devanagari'
    for e in y['entities']:
        a=e['text'].split()
        if not any(c.isalpha() for c in e['text']): return 'no letter in span'
        if a[0] in ('ने','में','से','को','का','की','के','पर') or a[-1] in (
            'ने','में','से','को','का','की','के','पर'): return 'case marker at edge'
        if len(a)>8: return 'span over 8 words'
    return 'eligible'

def main(path):
    if not path:
        from huggingface_hub import hf_hub_download
        path=hf_hub_download('ai4bharat/naamapadam','data/hi_IndicNER_v1.0.zip',
                             repo_type='dataset',revision=REV)
    assert hashlib.sha256(Path(path).read_bytes()).hexdigest()==SHA
    z=zipfile.ZipFile(path)
    Path('dataset').mkdir(exist_ok=True)
    seen, audit, examples={}, {}, {}
    rng=random.Random(42)
    for split,n in [('test',None),('val',256),('train',4096)]:
        pool=[]
        keys=seen[split]=set()
        counts=Counter()
        issues=Counter()
        with z.open('hi_'+split+'.json') as f:
            for i,line in enumerate(f):
                raw=json.loads(line)
                w,t=raw['words'],raw['ner']
                s=' '.join(w)
                h=key(s)
                duplicate=h in keys
                keys.add(h)
                y,bad=convert(w,t)
                r=dict(id=i,sentence=s,output=y)
                if bad: issues['BIO anomalies']+=1
                if split=='test':
                    pool.append(r)
                    continue
                if h in seen['test']: why='test overlap'
                elif split=='train' and h in seen['val']: why='validation overlap'
                elif duplicate: why='repeat'
                elif split=='val': why='orphan I' if bad else 'eligible'
                else: why=reason(w,y,bad)
                counts[why]+=1
                if why!='eligible':
                    if split=='train' and why not in ('repeat','test overlap','validation overlap'):
                        group=examples.setdefault(why,[])
                        if len(group)<12: group.append(dict(**r,tags=t))
                    continue
                if len(pool)<n: pool.append(r)
                else:
                    j=rng.randrange(counts['eligible'])
                    if j<n: pool[j]=r
        if n: rng.shuffle(pool)
        audit[split]=dict(rows=i+1,unique=len(keys),extra_copies=i+1-len(keys),
                          rules=counts,issues=issues,selected=len(pool),
                          sampled_out=counts['eligible']-n if n else 0,
                          empty=sum(not r['output']['entities'] for r in pool),
                          entities=Counter(e['type'] for r in pool for e in r['output']['entities']))
        save('dataset/train.jsonl' if split=='train' else split+'.jsonl',pool)
    audit['shared_unique']={a+'-'+b:len(seen[a]&seen[b]) for a,b in combinations(seen,2)}
    audit['all_three']=len(set.intersection(*seen.values()))
    for name,obj in [('audit',audit),('examples',examples)]:
        Path(name+'.json').write_text(json.dumps(obj,indent=2,ensure_ascii=False),encoding='utf8')
    print(audit)

if __name__=='__main__':
    main(sys.argv[1] if len(sys.argv)>1 else None)
