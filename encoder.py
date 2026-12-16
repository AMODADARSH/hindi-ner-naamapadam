"""Same-sample MuRIL control. Select on projected validation F1 only."""
import json, random, time, zipfile, hashlib, sys
from pathlib import Path
import torch
from transformers import AutoTokenizer, AutoModelForTokenClassification, set_seed, get_linear_schedule_with_warmup
from huggingface_hub import hf_hub_download
from prepare import convert, read, save, key, dump, REV, SHA
from score import evaluate, metrics

MODEL='google/muril-base-cased'
REVISION='afd9f36c7923d54e97903922ff1b260d091d202f'
TAGS=['O','B-PER','I-PER','B-ORG','I-ORG','B-LOC','I-LOC']
BATCH=16
PILOT='--pilot' in sys.argv
EPOCHS=5 if PILOT else 8

def aligned(z,split,rows):
    ids={r['id'] for r in rows}
    with z.open('hi_'+split+'.json') as f:
        raw={i:json.loads(line) for i,line in enumerate(f) if i in ids}
    result=[]
    for row in rows:
        source=raw[row['id']]
        words,tags=source['words'],source['ner']
        assert ' '.join(words)==row['sentence']
        assert convert(words,tags)==(row['output'],False)
        result.append((words,tags))
    return result

def fresh(z):
    # First 256 unique eligible validation rows outside both selection and test.
    blocked={key(r['sentence']) for p in ['val','test'] for r in read(p+'.jsonl')}
    out=[]
    with z.open('hi_val.json') as f:
        for i,line in enumerate(f):
            x=json.loads(line)
            s=' '.join(x['words'])
            y,bad=convert(x['words'],x['ner'])
            if bad or key(s) in blocked: continue
            blocked.add(key(s))
            out.append(dict(id=i,sentence=s,output=y))
            if len(out)==256: break
    assert len(out)==256
    save('fresh.jsonl',out)

def now():
    torch.cuda.synchronize()
    return time.perf_counter()

def main():
    assert torch.cuda.is_available()
    set_seed(42)
    source=hf_hub_download('ai4bharat/naamapadam','data/hi_IndicNER_v1.0.zip',repo_type='dataset',revision=REV)
    assert hashlib.sha256(Path(source).read_bytes()).hexdigest()==SHA
    z=zipfile.ZipFile(source)
    fresh(z)
    tr=read('dataset/train.jsonl')
    dev=read('val.jsonl')
    train=aligned(z,'train',tr)
    assert len(train)==4096
    tok=AutoTokenizer.from_pretrained(MODEL,revision=REVISION,use_fast=True)
    model=AutoModelForTokenClassification.from_pretrained(MODEL,revision=REVISION,
        id2label=dict(enumerate(TAGS)),label2id={k:i for i,k in enumerate(TAGS)},num_labels=7).cuda()
    if PILOT:
        opt=torch.optim.AdamW(model.parameters(),lr=3e-5,weight_decay=.01)
    else:
        model.bert.embeddings.word_embeddings.requires_grad_(False)
        opt=torch.optim.AdamW([{'params':model.bert.parameters(),'lr':5e-5},
                               {'params':model.classifier.parameters(),'lr':1e-3}],weight_decay=.01)
        weights=torch.tensor([.35]+[1.]*6,device='cuda')
    steps=len(train)//BATCH*EPOCHS
    scheduler=get_linear_schedule_with_warmup(opt,steps//10,steps)
    scale=torch.amp.GradScaler('cuda')
    info=dict(model=MODEL,revision=REVISION,seed=42,gpu=torch.cuda.get_device_name(),
              parameters=model.num_parameters(),batch=BATCH,epochs=EPOCHS,lr=5e-5,
              head_lr=.001,background_weight=.35,frozen_word_embeddings=True,
              precision='fp16 AMP',torch=str(torch.__version__),history=[])
    def prepare(words):
        batch=tok(words,is_split_into_words=True,padding=True,return_tensors='pt')
        assert batch.input_ids.size(1)<=512
        positions=[]
        for j,w in enumerate(words):
            ids=batch.word_ids(j)
            pos=[i for i,k in enumerate(ids) if k is not None and k!=ids[i-1]]
            assert [ids[i] for i in pos]==list(range(len(w)))
            positions.append(pos)
        return batch.to('cuda'),positions

    @torch.inference_mode()
    def predict(sentences):
        model.eval()
        raw=[]
        for start in range(0,len(sentences),BATCH):
            words=[s.split() for s in sentences[start:start+BATCH]]
            batch,idx=prepare(words)
            with torch.autocast('cuda',dtype=torch.float16):
                labels=model(**batch).logits.argmax(-1).cpu().tolist()
            for w,p,l in zip(words,idx,labels):
                raw.append(dump(convert(w,[TAGS[l[i]] for i in p])[0]))
        return raw

    rng=random.Random(42)
    best=-1
    torch.cuda.reset_peak_memory_stats()
    start=now()
    for epoch in range(1,EPOCHS+1):
        rng.shuffle(train)
        model.train()
        total=count=0
        for i in range(0,len(train),BATCH):
            words,tags=zip(*train[i:i+BATCH])
            batch,idx=prepare(list(words))
            target=torch.full(batch.input_ids.shape,-100,dtype=torch.long)
            for j,(p,l) in enumerate(zip(idx,tags)):
                target[j,p]=torch.tensor([TAGS.index(t) for t in l])
            opt.zero_grad(set_to_none=True)
            with torch.autocast('cuda',dtype=torch.float16):
                if PILOT:
                    loss=model(**batch,labels=target.cuda()).loss
                else:
                    logits=model(**batch).logits
                    loss=torch.nn.functional.cross_entropy(logits.reshape(-1,7),
                        target.cuda().flatten(),weight=weights)
            assert torch.isfinite(loss)
            scale.scale(loss).backward()
            scale.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(),1.)
            old=scale.get_scale()
            scale.step(opt)
            scale.update()
            if scale.get_scale()>=old: scheduler.step()
            n=sum(map(len,words)) if PILOT else float(sum(.35 if t=='O' else 1 for seq in tags for t in seq))
            total+=loss.item()*n
            count+=n
        raw=predict([r['sentence'] for r in dev])
        f1=float(metrics(evaluate(dev,raw)[0].sum(0))[-1,2])
        info['history'].append(dict(epoch=epoch,train_loss=total/count,validation_f1=f1))
        if f1>best:
            best=f1
            info['best_epoch']=epoch
            torch.save(model.state_dict(),'pilot.pt' if PILOT else 'best.pt')
            save('pilot.val.jsonl' if PILOT else 'encoder.val.jsonl',raw)
        print(info['history'][-1],flush=True)
    info.update(train_seconds=now()-start,peak_GiB=torch.cuda.max_memory_allocated()/2**30)
    if PILOT:
        info.update(lr=3e-5,head_lr=3e-5,background_weight=1,frozen_word_embeddings=False)
        Path('pilot-reproduction.json').write_text(json.dumps(info,indent=2))
        return
    model.load_state_dict(torch.load('best.pt',weights_only=True,map_location='cpu'))
    test=[r['sentence'] for r in read('test.jsonl')]
    start=now()
    raw=predict(test)
    info['test_seconds']=now()-start
    save('encoder.raw.jsonl',raw)
    info['tokens']=sum(len(x) for x in tok(test,add_special_tokens=False)['input_ids'])
    info['rows']=len(test)
    Path('encoder.json').write_text(json.dumps(info,indent=2))
    print(info)

if __name__=='__main__': main()
