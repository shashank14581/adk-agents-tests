"""Synthetic retrieval-budget factorial pilot. No LLM or ADK execution."""
import argparse, csv, json, math, random, re, sys, platform
from dataclasses import dataclass, replace
from pathlib import Path
import numpy as np
import aak_core as offline

UPSTREAM = 'e4d787ead45cf91e1c8850b59c82f997e862ad70'
BUDGETS = (1,2,3,4,6)
SEEDS = (11,22,33,44,55)
LAMBDA = .35
DIM = 8
# Matched candidate set: all 10 candidates pass upstream's root relevance gate.
WORDS = ('review queue project status assigned owner record update schedule service client request '
         'office task region change detail account meeting report audit process ticket note '
         'document version approved pending summary policy case operations support delivery check').split()

def unit(v):
    return v/np.linalg.norm(v)

def cosine(a,b):
    return float(np.dot(unit(np.asarray(a)),unit(np.asarray(b))))

def embed(rng,q,s):
    noise = rng.normal(size=DIM); noise -= noise.dot(q)*q
    return s*q+math.sqrt(1-s*s)*unit(noise)

@dataclass
class Episode:
    episode_id: str
    query: tuple
    docs: list
    gold: str
    difficulty: str

class Backend:
    def __init__(self,name):
        self.name=name
        if name=='upstream':
            from agentic_ai.memory.emotion.tree_attention import TreeAttentionEngine
            from agentic_ai.memory.emotion.topology import EventTree, EventTreeNode
            from agentic_ai.memory.emotion.config import EmotionConfig
            from agentic_ai.memory.emotion.rl import LinearQLearner
            self.engine=TreeAttentionEngine(); self.Tree=EventTree; self.Node=EventTreeNode
            self.Config=EmotionConfig; self.Q=LinearQLearner
        else:
            self.engine=offline.TreeAttentionEngine(); self.Tree=offline.EventTree
            self.Node=offline.EventTreeNode; self.Q=offline.LinearQLearner
    def learner(self,dim,seed):
        if self.name=='upstream':
            c=self.Config(); c=replace(c,reinforcement_learning=replace(c.reinforcement_learning,seed=seed))
            return self.Q(dim,len(BUDGETS),c)
        return self.Q(dim,len(BUDGETS),seed=seed)
    def tree(self,mid,root,details):
        rid=mid+':root'; tree=self.Tree(self.Node(rid,'event-root',None,tuple(root),'synthetic'))
        for i,v in enumerate(details):
            tree.add(self.Node(f'{mid}:e{i}','evidence',rid,tuple(v),'synthetic'))
        return tree

def episodes(seed,split,n,backend):
    # Separate RNG streams by split; no train/validation/test document reuse.
    rng=np.random.default_rng(np.random.SeedSequence([seed,split])); out=[]
    for i in range(n):
        q=unit(rng.normal(size=DIM)); easy=bool(rng.integers(2)); g=int(rng.integers(10)); docs=[]
        for j in range(10):
            mid=f's{seed}-{split}-{i}-d{j}'
            if j==g:
                rs=rng.uniform(.89,.99) if easy else rng.uniform(.60,.90)
                ds=rng.uniform(.80,.98,3)
            else:
                rs=rng.uniform(.56,.85) if easy else rng.uniform(.57,.94)
                ds=rng.uniform(.05,.90,3)
            root=embed(rng,q,rs); details=[embed(rng,q,x) for x in ds]
            # Text length independent of relevance; answer marker used only by scoring environment.
            words=rng.choice(WORDS,size=int(rng.integers(45,101)))
            body=' '.join(words)+f' reference code {int(rng.integers(100000,999999))}.'
            text=f'[{mid}] {body}'
            docs.append(dict(id=mid,root=tuple(root),tree=backend.tree(mid,root,details),text=text))
        out.append(Episode(f's{seed}-{split}-{i}',tuple(q),docs,docs[g]['id'],'easy' if easy else 'hard'))
    return out

class Counter:
    def __init__(self,kind,output):
        self.kind=kind
        if kind=='sentencepiece':
            import sentencepiece as spm
            rng=np.random.default_rng(777)
            corpus=[' '.join(rng.choice(WORDS,size=int(rng.integers(45,101))))+f' reference code {rng.integers(100000,999999)}.' for _ in range(2000)]
            # Independent synthetic tokenizer training corpus, no evaluation documents.
            path=output/'tokenizer_train.txt'; path.write_text('\n'.join(corpus)+'\n')
            spm.SentencePieceTrainer.train(input=str(path),model_prefix=str(output/'tokenizer'),vocab_size=256,model_type='bpe',shuffle_input_sentence=False,num_threads=1,minloglevel=2)
            self.enc=spm.SentencePieceProcessor(model_file=str(output/'tokenizer.model'))
        if kind=='cl100k_base':
            import tiktoken
            self.enc=tiktoken.get_encoding(kind)
    def __call__(self,text):
        if self.kind in ('cl100k_base','sentencepiece'): return len(self.enc.encode(text))
        return len(re.findall(r'\w+|[^\w\s]',text,flags=re.UNICODE))

def rank(ep,backend,tree_on):
    scores=[]
    for d in ep.docs:
        r=cosine(ep.query,d['root'])
        if r<.55: continue
        # Same 50/50 AAK default mixture; no retention or salience differences in this pilot.
        s=.5*r+.5*cosine(ep.query,backend.engine.attend(ep.query,d['tree']).tree_embedding) if tree_on else r
        scores.append((s,d))
    return sorted(scores,key=lambda x:(-x[0],x[1]['id']))

def prepare(ep,backend,tree_on,counter):
    ranked=rank(ep,backend,tree_on); s=np.array([x[0] for x in ranked]); ids=[d['id'] for _,d in ranked]
    # Policy observes rank confidence only; no answer ID, difficulty tag or test reward.
    state=tuple([s[0],s[0]-s[1],s[0]-s[2],s[0]-s[5],s[:6].mean(),s[:6].std()])
    costs=[counter('\n\n'.join(d['text'] for _,d in ranked[:k])) for k in BUDGETS]
    hits=[int(ep.gold in ids[:k]) for k in BUDGETS]
    return ep,state,costs,hits,ids

def reward(hit,cost):
    return hit-LAMBDA*cost/500.0

def run(args):
    output=Path(args.out); output.mkdir(parents=True,exist_ok=True)
    backend=Backend(args.backend); counter=Counter(args.tokenizer,output); rows=[]; policy_logs=[]
    for seed in SEEDS:
        sets=[episodes(seed,s,n,backend) for s,n in enumerate((args.train,args.val,args.test))]
        for tree_on in (False,True):
            train,val,test=[[prepare(e,backend,tree_on,counter) for e in part] for part in sets]
            # Fixed budget tuned on validation by same objective as policy.
            best=max(range(len(BUDGETS)),key=lambda a: np.mean([reward(h[a],c[a]) for _,_,c,h,_ in val]))
            learner=backend.learner(6,seed)
            # Terminal contextual bandit; one observed action reward per training episode.
            rng=np.random.default_rng(seed)
            for epoch in range(args.epochs):
                for idx in rng.permutation(len(train)):
                    _,state,c,h,_=train[idx]; a=learner.select_action(state,explore=True)
                    learner.update(state,a,reward(h[a],c[a]),state,terminal=True)
            policy_logs.append(dict(seed=seed,tree=tree_on,validation_fixed_k=BUDGETS[best],weights=learner.weights.tolist(),bias=learner.bias.tolist()))
            for ep,state,c,h,ids in test:
                modes={f'fixed_k{k}':a for a,k in enumerate(BUDGETS)}
                modes['fixed_tuned']=best; modes['adaptive_q']=learner.select_action(state,explore=False)
                for mode,a in modes.items():
                    rows.append(dict(seed=seed,episode=ep.episode_id,difficulty=ep.difficulty,tree=tree_on,mode=mode,k=BUDGETS[a],retrieval_tokens=c[a],evidence_hit=h[a],utility=reward(h[a],c[a]),gold_id=ep.gold,selected_ids=';'.join(ids[:BUDGETS[a]])))
    with (output/'per_query.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=rows[0]); w.writeheader(); w.writerows(rows)
    (output/'policies.json').write_text(json.dumps(policy_logs,indent=2))
    summary=[]
    for tree_on in (False,True):
        for mode in [f'fixed_k{k}' for k in BUDGETS]+['fixed_tuned','adaptive_q']:
            subset=[r for r in rows if r['tree']==tree_on and r['mode']==mode]
            summary.append(dict(tree=tree_on,mode=mode,n=len(subset),mean_tokens=np.mean([r['retrieval_tokens'] for r in subset]),hit_rate=np.mean([r['evidence_hit'] for r in subset]),mean_k=np.mean([r['k'] for r in subset]),utility=np.mean([r['utility'] for r in subset])))
    with (output/'summary.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=summary[0]); w.writeheader(); w.writerows(summary)
    # Paired differences with hierarchical bootstrap (seeds then paired queries within seed).
    rng=np.random.default_rng(20261214); contrasts=[]
    groups={(r['tree'],r['mode'],r['seed'],r['episode']):r for r in rows}
    for name,aa,bb in [('tree_effect_k6',(True,'fixed_k6'),(False,'fixed_k6')),('rl_effect_tree',(True,'adaptive_q'),(True,'fixed_tuned')),('rl_effect_no_tree',(False,'adaptive_q'),(False,'fixed_tuned')),('full_vs_root_k6',(True,'adaptive_q'),(False,'fixed_k6')),('full_vs_root_tuned',(True,'adaptive_q'),(False,'fixed_tuned')),('full_vs_tree_k3',(True,'adaptive_q'),(True,'fixed_k3')),('full_vs_tree_k6',(True,'adaptive_q'),(True,'fixed_k6')),('full_vs_tree_k4',(True,'adaptive_q'),(True,'fixed_k4')),('tree_k3_vs_root_k6',(True,'fixed_k3'),(False,'fixed_k6'))]:
        data=[]
        for seed in SEEDS:
            a=[r for r in rows if (r['tree'],r['mode'],r['seed'])==(*aa,seed)]
            b=[groups[(*bb,seed,r['episode'])] for r in a]
            data.append(np.array([[x['retrieval_tokens']-y['retrieval_tokens'],x['evidence_hit']-y['evidence_hit'],x['utility']-y['utility']] for x,y in zip(a,b)]))
        data=np.array(data); draws=[]
        for _ in range(1000):
            ss=rng.integers(len(SEEDS),size=len(SEEDS)); ii=rng.integers(args.test,size=(len(SEEDS),args.test)); draws.append(data[ss[:,None],ii].mean(axis=(0,1)))
        lo,hi=np.percentile(draws,[2.5,97.5],axis=0); mean=data.mean(axis=(0,1))
        contrasts.append(dict(contrast=name,token_delta=mean[0],token_ci_low=lo[0],token_ci_high=hi[0],hit_delta=mean[1],hit_ci_low=lo[1],hit_ci_high=hi[1],utility_delta=mean[2],utility_ci_low=lo[2],utility_ci_high=hi[2]))
    with (output/'contrasts.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=contrasts[0]); w.writeheader(); w.writerows(contrasts)
    meta=dict(backend=args.backend,tokenizer=args.tokenizer,token_count_type='regex proxy' if args.tokenizer=='regex' else ('synthetic SentencePiece BPE (not Gemini)' if args.tokenizer=='sentencepiece' else 'cl100k_base tokenizer (not Gemini)'),upstream_reference_commit=UPSTREAM,seeds=SEEDS,train_per_seed=args.train,validation_per_seed=args.val,test_per_seed=args.test,epochs=args.epochs,budgets=BUDGETS,reward_cost_weight=LAMBDA,python=sys.version,numpy=np.__version__,platform=platform.platform(),llm_calls=0,adk_calls=0)
    (output/'metadata.json').write_text(json.dumps(meta,indent=2))
    for r in summary: print(r)
    for r in contrasts: print(r)

if __name__=='__main__':
    p=argparse.ArgumentParser(); p.add_argument('--backend',choices=['offline','upstream'],default='offline'); p.add_argument('--tokenizer',choices=['regex','cl100k_base','sentencepiece'],default='regex'); p.add_argument('--train',type=int,default=800); p.add_argument('--val',type=int,default=200); p.add_argument('--test',type=int,default=400); p.add_argument('--epochs',type=int,default=5); p.add_argument('--out',default='results'); run(p.parse_args())
