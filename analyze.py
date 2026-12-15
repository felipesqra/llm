#!/usr/bin/env python3
"""Reproduz tabelas, figuras, validação, amostras e especialização MoE."""
import argparse
from pathlib import Path
import math, random, re, hashlib, gc
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import torch
from tokenizers import Tokenizer
from gpt2.models import BASE, CONFIGS, FILES, LOGS, build_model as construct_model
from gpt2.io import load_model as load_checkpoint
from gpt2.evaluation import evaluate_text as score_text, generate as generate_text

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('--data-dir', required=True, type=Path)
parser.add_argument('--checkpoint-dir', type=Path, default=Path('checkpoints'))
parser.add_argument('--output-dir', type=Path, default=Path('analysis_reproduced'))
parser.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
parser.add_argument('--seed', type=int, default=123)
args = parser.parse_args()
WORK_DIR, DATA_DIR, OUT = args.checkpoint_dir, args.data_dir, args.output_dir
METRICS, FIGURES, TABLES = [OUT / x for x in ('metrics', 'figures', 'tables')]
for p in (METRICS, FIGURES, TABLES): p.mkdir(parents=True, exist_ok=True)
SEED, EVAL_BATCH = args.seed, 8
device = torch.device(args.device)
random.seed(SEED); np.random.seed(SEED); torch.manual_seed(SEED)
def display(value):
    print(value.head(30).to_string(index=False) if isinstance(value, pd.DataFrame) else value)
def load_model(name):
    model, _, _ = load_checkpoint(WORK_DIR / FILES[name], device, name)
    return model

def build_model(name):
    path = WORK_DIR / FILES[name]
    if path.exists():
        ck = torch.load(path, map_location='cpu', weights_only=True)
        config = ck.get('config', ck.get('schedule', {}).get('config', CONFIGS[name]))
        del ck
        return construct_model(name, config)
    return construct_model(name)

def save_table(df, name):
    df.to_csv(METRICS / f'{name}.csv', index=False)
    (TABLES / f'{name}.tex').write_text(df.to_latex(index=False, float_format='%.4f', escape=True))

def save_plot(name):
    plt.tight_layout()
    plt.savefig(FIGURES / f'{name}.pdf', bbox_inches='tight')
    plt.savefig(FIGURES / f'{name}.png', dpi=200, bbox_inches='tight')
    plt.close()

logs = {name: pd.read_csv(WORK_DIR / file).sort_values('step') for name,file in LOGS.items()}
budgets = {name: int(df.iloc[-1]['tokens']) for name, df in logs.items()}
if len(set(budgets.values())) != 1:
    raise ValueError(f'Os modelos têm orçamentos de tokens diferentes: {budgets}')
bench = pd.read_csv(WORK_DIR / 'vanilla_optimization_benchmarks.csv')
bench = bench[bench.tokens_per_second.gt(0)].drop_duplicates('experiment', keep='last').copy()
base = bench.loc[bench.experiment.eq('vanilla_fp32')].iloc[0]
bench['speedup'] = bench.tokens_per_second / base.tokens_per_second
bench['memory_reduction_pct'] = 100*(1-bench.peak_memory_gib/base.peak_memory_gib)
save_table(bench,'optimization_comparison'); display(bench)
for metric in ['tokens_per_second','peak_memory_gib']:
    bench.plot.bar(x='experiment',y=metric,legend=False,rot=25)
    plt.ylabel(metric); save_plot('optimization_'+metric)

rows=[]
for name, df in logs.items():
    model=build_model(name)
    total=sum(p.numel() for p in model.parameters())
    active=total
    if name.startswith('moe'):
        for block in model.trf_blocks:
            active -= (CONFIGS[name]['num_experts']-CONFIGS[name]['top_k'])*sum(p.numel() for p in block.ff.experts[0].parameters())
    del model
    last=df.iloc[-1]
    wall=last.get('wall_seconds', np.nan)
    memory=last.get('peak_memory_gib', np.nan)
    if (WORK_DIR / FILES[name]).exists() and (pd.isna(wall) or pd.isna(memory)):
        ck=torch.load(WORK_DIR / FILES[name],map_location='cpu',weights_only=True)
        wall=ck.get('wall_seconds',wall); memory=ck.get('peak_memory_gib',ck.get('peak_memory',memory)); del ck
    rows.append(dict(model=name,step=last.step,tokens=last.tokens,train_loss=last.train_loss,val_loss=last.val_loss,perplexity=last.perplexity,total_params=total,active_params=active,wall_seconds=wall,peak_memory_gib=memory,effective_tokens_s=last.tokens/wall))
comparison=pd.DataFrame(rows)
save_table(comparison,'model_comparison'); display(comparison)
for metric in ['train_loss','val_loss','perplexity']:
    for name,df in logs.items(): plt.plot(df.tokens/1e6,df[metric],label=name)
    plt.xlabel('Training tokens (millions)'); plt.ylabel(metric); plt.legend(); save_plot(metric)
comparison.plot.bar(x='model',y=['total_params','active_params'],rot=20); save_plot('parameters')
comparison.plot.bar(x='model',y='effective_tokens_s',rot=20,legend=False); save_plot('effective_throughput')

routing=[]
for name in ['moe_active','moe_total']:
    df=logs[name]
    for layer in range(4):
        p=df[[f'L{layer}_E{e}' for e in range(8)]].to_numpy()
        p=p/p.sum(axis=1,keepdims=True)
        for i, row in enumerate(p):
            entropy=-sum(q*math.log(q) for q in row if q>0)/math.log(8)
            for e,q in enumerate(row): routing.append(dict(model=name,step=df.step.iloc[i],layer=layer,expert=e,fraction=q,entropy=entropy))
        plt.plot(df.tokens/1e6,p); plt.axhline(1/8,ls='--',color='gray'); plt.xlabel('Training tokens (millions)'); plt.ylabel('Assignment fraction'); plt.legend([f'E{e}' for e in range(8)],ncol=4); save_plot(f'{name}_layer{layer}_utilization')
routing=pd.DataFrame(routing); save_table(routing,'expert_utilization')
entropy=routing[['model','step','layer','entropy']].drop_duplicates(); save_table(entropy,'expert_entropy')
for (name,layer),df in entropy.groupby(['model','layer']): plt.plot(df.step,df.entropy,label=f'{name} L{layer}')
plt.xlabel('Step'); plt.ylabel('Normalized entropy'); plt.legend(fontsize=7,ncol=2); save_plot('routing_entropy')
display(routing.groupby(['model','layer']).fraction.agg(['min','max']))

hashes=[]
for name,file in FILES.items():
    path=WORK_DIR/file
    digest=None
    if path.exists():
        h=hashlib.sha256()
        with path.open('rb') as f:
            for chunk in iter(lambda:f.read(1024*1024),b''): h.update(chunk)
        digest=h.hexdigest()
    hashes.append(dict(model=name,file=file,sha256=digest,status='available' if digest else 'missing'))
save_table(pd.DataFrame(hashes),'checkpoint_hashes'); display(pd.DataFrame(hashes))
tokenizer=Tokenizer.from_file(str(DATA_DIR/'tokenizer_16k/tokenizer.json'))
eot=tokenizer.token_to_id('<|endoftext|>')
assert eot is not None

def evaluate_text(model, path):
    return score_text(model, tokenizer, path, EVAL_BATCH)

results=[]
for name,file in FILES.items():
    if not (WORK_DIR/file).exists(): print('Missing:',file); continue
    model=load_model(name)
    results.append(dict(model=name,**evaluate_text(model,DATA_DIR/'val.txt')))
    del model; gc.collect(); torch.cuda.empty_cache()
    save_table(pd.DataFrame(results),'validation_evaluation')
display(pd.DataFrame(results))

FUNCTION_WORDS=set('a o as os um uma uns umas de do da dos das em no na nos nas por para com sem sob sobre entre e ou mas que se como ao aos à às pelo pela pelos pelas este esta esse essa isso isto aquele aquela não já mais muito também'.split())
CITATION=re.compile(r'\([^()\n]{0,100}\b(?:19|20)\d{2}[a-z]?[^()\n]{0,40}\)')
WORD=re.compile(r'\w+|[^\w\s]',re.UNICODE)
CATEGORIES=['citation','number','function_word','punctuation','other']

def classify_offsets(text,offsets):
    labels=np.full(len(text),4,dtype=np.int8)
    for match in WORD.finditer(text):
        word=match.group(); a,b=match.span()
        if word.isnumeric(): labels[a:b]=1
        elif word.lower() in FUNCTION_WORDS: labels[a:b]=2
        elif not any(c.isalnum() for c in word): labels[a:b]=3
    for match in CITATION.finditer(text): labels[match.start():match.end()]=0
    return np.array([int(labels[a:b].min()) if b>a else 4 for a,b in offsets],dtype=np.int64)

@torch.inference_mode()
def collect_routing(model,documents):
    captured={}; handles=[]; counts={}
    def hook_for(layer):
        def hook(module,args,output): captured[layer]=output[2].detach().cpu().numpy()
        return hook
    for layer,block in enumerate(model.trf_blocks): handles.append(block.ff.router.register_forward_hook(hook_for(layer)))
    try:
        for doc in documents.itertuples(index=False):
            text=doc.texto; center=str(doc.sigla_centro)
            enc=tokenizer.encode(text,add_special_tokens=False)
            cats=classify_offsets(text,enc.offsets)
            context = model.pos_emb.num_embeddings
            for start in range(0,len(enc.ids),context):
                end=start+context; ids=enc.ids[start:end]; category=cats[start:end]
                captured.clear(); model(torch.tensor([ids],device=device))
                for layer,selected in captured.items():
                    for group, label, mask in [('center',center,np.ones(len(ids),dtype=bool))]+[('token',cat,category==i) for i,cat in enumerate(CATEGORIES)]:
                        key=(layer,group,label)
                        counts.setdefault(key,np.zeros(8,dtype=np.int64))
                        counts[key]+=np.bincount(selected[mask].ravel(),minlength=8)
    finally:
        for h in handles: h.remove()
    return pd.DataFrame([dict(layer=l,group=g,category=c,expert=e,count=int(v)) for (l,g,c),arr in counts.items() for e,v in enumerate(arr)])

docs=pd.read_parquet(DATA_DIR/'val.parquet',columns=['texto','sigla_centro']).dropna()
print('Documents analyzed:',len(docs))
all_counts=[]
for name in ['moe_active','moe_total']:
    if not (WORK_DIR/FILES[name]).exists(): continue
    model=load_model(name); counts=collect_routing(model,docs); counts['model']=name; all_counts.append(counts)
    del model; gc.collect(); torch.cuda.empty_cache()
if all_counts:
    specialization=pd.concat(all_counts,ignore_index=True)
    keys=['model','layer','group']
    specialization['fraction']=specialization['count']/specialization.groupby(keys+['category'])['count'].transform('sum').replace(0,np.nan)
    baseline=specialization.groupby(keys+['expert'])['count'].sum().rename('expert_total').reset_index()
    baseline['baseline']=baseline.expert_total/baseline.groupby(keys).expert_total.transform('sum')
    specialization=specialization.merge(baseline,on=keys+['expert'])
    specialization['lift']=specialization.fraction/specialization.baseline.replace(0,np.nan)
    save_table(specialization,'expert_specialization_lift')
    for group in ['token','center']:
        save_table(specialization[specialization.group.eq(group)],f'expert_{group}_specialization')
    for (name,layer,group),df in specialization.groupby(keys):
        matrix=df.pivot(index='category',columns='expert',values='lift')
        plt.figure(figsize=(8,max(3,len(matrix)*.35))); plt.imshow(matrix,aspect='auto',cmap='coolwarm',vmin=0,vmax=max(2,np.nanmax(matrix.to_numpy())))
        plt.yticks(range(len(matrix)),matrix.index); plt.xticks(range(8),matrix.columns); plt.colorbar(label='Lift'); save_plot(f'{name}_L{layer}_{group}_lift')

samples=[]
for name,file in FILES.items():
    if not (WORK_DIR/file).exists(): continue
    model=load_model(name)
    for prompt in ['Nos últimos anos,','Este trabalho tem como objetivo','No contexto brasileiro,']:
        continuation = generate_text(model, tokenizer, prompt, seed=SEED,
                                     temperature=.3, top_k=40, max_new_tokens=100)
        samples.append(dict(model=name, prompt=prompt, continuation=continuation,
                            seed=SEED, temperature=.3, top_k=40, max_new_tokens=100))
    del model; gc.collect(); torch.cuda.empty_cache()
if samples: save_table(pd.DataFrame(samples),'generated_samples'); display(pd.DataFrame(samples))


print('Resultados salvos em:', OUT.resolve())
