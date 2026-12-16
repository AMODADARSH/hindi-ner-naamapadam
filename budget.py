from prepare import MODEL,VERSION,read,dump,Path
from tokenizers import Tokenizer
import sys
import numpy as np

SYSTEM='Extract named people (PER), organizations (ORG) and locations (LOC) in order. Copy exact spans including repeats. Output JSON only: {"entities":[{"text":"...","type":"LOC"}]}. If none, return {"entities":[]}.'

def prompt(s):
    return '<|im_start|>system\n'+SYSTEM+'<|im_end|>\n<|im_start|>user\n'+s+'<|im_end|>\n<|im_start|>assistant\n'

def encode(tok,r):
    a=tok.encode(prompt(r['sentence']),add_special_tokens=False)
    b=tok.encode(dump(r['output'])+'<|im_end|>',add_special_tokens=False)
    return a+b,[-100]*len(a)+b

if __name__=='__main__':
    if len(sys.argv)>1: path=sys.argv[1]
    else:
        from huggingface_hub import hf_hub_download
        path=hf_hub_download(MODEL,'tokenizer.json',revision=VERSION)
    tok=Tokenizer.from_file(path)
    def counts(strings):
        return [len(t.ids) for t in tok.encode_batch(strings,add_special_tokens=False)]
    test=[r['sentence'] for r in read('test.jsonl')]
    total=sum(counts(test))
    words=sum(len(s.split()) for s in test)
    data=dict(tokens=total,words=words,mean=total/len(test),per_word=total/words)
    for name in ['dataset/train','val']:
        rows=read(name+'.jsonl')
        full=np.array(counts([prompt(r['sentence']) for r in rows]))+counts(
            [dump(r['output'])+'<|im_end|>' for r in rows])
        data[name]=dict(max=int(max(full)),p95=float(np.percentile(full,95)),total=int(sum(full)))
    print(data)
    Path('budget.json').write_text(dump(data),encoding='utf8')
