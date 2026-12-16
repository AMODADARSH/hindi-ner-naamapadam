import gc,sys,time,json,random,subprocess
from pathlib import Path
import torch
from transformers import AutoModelForCausalLM,AutoTokenizer,set_seed
from peft import LoraConfig,get_peft_model,PeftModel
from prepare import read,save,MODEL,VERSION
from budget import prompt,encode

assert torch.cuda.is_available(),'Select a free GPU runtime'
bf=torch.cuda.is_bf16_supported() and torch.cuda.get_device_capability()[0]>=8
dtype=torch.bfloat16 if bf else torch.float16
tok=AutoTokenizer.from_pretrained(MODEL,revision=VERSION,padding_side='left')
tok.pad_token='<|endoftext|>'
config=dict(model=MODEL,revision=VERSION,gpu=torch.cuda.get_device_name(),
            GiB=torch.cuda.get_device_properties(0).total_memory/2**30,
            dtype=str(dtype),seed=42,lr=2e-4,epochs=2,batch=4,accum=4,
            rank=16,alpha=32,dropout=.05,targets=['q_proj','v_proj'],
            inference_batch=12,max_new_tokens=192,torch=torch.__version__)
Path('environment.txt').write_bytes(subprocess.check_output([sys.executable,'-m','pip','freeze']))
def log(name,d):
    print(name,d,flush=True)
    Path(name+'.json').write_text(json.dumps(d,indent=2))

def load():
    set_seed(42)
    m=AutoModelForCausalLM.from_pretrained(MODEL,revision=VERSION,torch_dtype=dtype,
                                          attn_implementation='sdpa').cuda()
    assert m.num_parameters()==494032768
    return m

def clock():
    torch.cuda.synchronize()
    return time.perf_counter()

def batches(rows):
    for i in range(0,len(rows),4):
        batch=rows[i:i+4]
        width=max(len(a) for a,b in batch)
        x,y=zip(*batch)
        def tensor(values,pad):
            return torch.tensor([a+[pad]*(width-len(a)) for a in values],device='cuda')
        ids=tensor(x,tok.pad_token_id)
        labels=tensor(y,-100)
        yield dict(input_ids=ids,attention_mask=ids.ne(tok.pad_token_id).long(),labels=labels)

def train(name,n):
    base=load()
    model=get_peft_model(base,LoraConfig(task_type='CAUSAL_LM',r=16,lora_alpha=32,
                target_modules=config['targets'],lora_dropout=.05,bias='none'))
    model.print_trainable_parameters()
    params=[p for p in model.parameters() if p.requires_grad]
    for p in params: p.data=p.data.float()
    opt=torch.optim.AdamW(params,lr=config['lr'],weight_decay=.01)
    scale=torch.amp.GradScaler('cuda',enabled=not bf)
    tr=[encode(tok,r) for r in read('dataset/train.jsonl')[:n]]
    dev=[encode(tok,r) for r in read('val.jsonl')]
    assert len(tr)==n and n%16==0
    rng=random.Random(42)
    best=float('inf')
    info=dict(config=config,n=n,history=[])
    torch.cuda.reset_peak_memory_stats()
    start=clock()
    for epoch in range(1,3):
        rng.shuffle(tr)
        model.train()
        loss_sum=tokens=0
        for step,b in enumerate(batches(tr),1):
            with torch.autocast('cuda',dtype=dtype):
                loss=model(**b,use_cache=False).loss
            if not torch.isfinite(loss): raise FloatingPointError(step)
            scale.scale(loss/4).backward()
            count=b['labels'].ne(-100).sum().item()
            loss_sum+=loss.item()*count
            tokens+=count
            if step%4==0:
                scale.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(params,1.)
                scale.step(opt)
                scale.update()
                opt.zero_grad(set_to_none=True)
            if step%100==0: print(name,epoch,step,loss_sum/tokens,flush=True)
        model.eval()
        total=den=0
        with torch.no_grad(),torch.autocast('cuda',dtype=dtype):
            for b in batches(dev):
                count=b['labels'].ne(-100).sum().item()
                total+=model(**b,use_cache=False).loss.item()*count
                den+=count
        val=total/den
        if val<best:
            best=val
            model.save_pretrained(name)
            info['best_epoch']=epoch
        info['history'].append(dict(epoch=epoch,train=loss_sum/tokens,validation=val))
        info.update(seconds=clock()-start,peak_GiB=torch.cuda.max_memory_allocated()/2**30)
        log(name+'.train',info)

@torch.inference_mode()
def predict(name,adapter=None):
    m=load()
    if adapter: m=PeftModel.from_pretrained(m,adapter)
    m.eval()
    rows=read('test.jsonl')
    out=[]
    start=clock()
    for i in range(0,len(rows),12):
        b=tok([prompt(r['sentence']) for r in rows[i:i+12]],padding=True,
              add_special_tokens=False,return_tensors='pt').to('cuda')
        ids=m.generate(**b,do_sample=False,max_new_tokens=192,pad_token_id=tok.pad_token_id,
                       eos_token_id=[tok.eos_token_id,tok.pad_token_id],use_cache=True)
        for seq in ids[:,b.input_ids.size(1):].tolist():
            while seq and seq[-1] in (tok.pad_token_id,tok.eos_token_id): seq.pop()
            out.append(tok.decode(seq,skip_special_tokens=False,clean_up_tokenization_spaces=False))
        if i%120==0: print(name,len(out),flush=True)
    log(name+'.infer',dict(config=config,seconds=clock()-start,rows=len(out)))
    save(name+'.raw.jsonl',out)

if __name__=='__main__':
    if len(sys.argv)>1:
        predict('main',sys.argv[1])
    else:
        start=clock()
        predict('base')
        for name,n in [('main',4096),('small',1024)]:
            gc.collect()
            torch.cuda.empty_cache()
            train(name,n)
        for name in ['main','small']:
            gc.collect()
            torch.cuda.empty_cache()
            predict(name,name)
        log('runtime',dict(total_wall_seconds=clock()-start))
