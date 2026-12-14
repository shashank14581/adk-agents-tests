"""Post-hoc tokenization of frozen policies; no retraining on evaluation data."""
import csv, json
from pathlib import Path
from collections import defaultdict
import numpy as np
from benchmark import Backend, episodes, Counter, SEEDS

def main():
    out=Path('tokenizer_sensitivity'); out.mkdir(exist_ok=True)
    counter=Counter('sentencepiece',out)
    # Frozen policies evaluated on first 50 test episodes per seed (250 paired queries).
    docs={}
    for seed in SEEDS:
        for ep in episodes(seed,2,50,Backend('offline')):
            docs[ep.episode_id]={d['id']:d['text'] for d in ep.docs}
    with open('results/per_query.csv') as f:
        rows=[r for r in csv.DictReader(f) if r['episode'] in docs]
    unique={(r['episode'],r['selected_ids']) for r in rows}
    keys=sorted(unique)
    texts=['\n\n'.join(docs[e][i] for i in ids.split(';')) for e,ids in keys]
    lengths=dict(zip(keys,map(len,counter.enc.encode(texts,out_type=int,num_threads=4))))
    groups=defaultdict(list)
    for r in rows:
        r['sentencepiece_tokens']=lengths[r['episode'],r['selected_ids']]
        groups[r['tree'],r['mode']].append(r)
    with (out/'per_query.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=rows[0]); w.writeheader(); w.writerows(rows)
    summary=[dict(tree=t,mode=m,n=len(g),mean_tokens=float(np.mean([r['sentencepiece_tokens'] for r in g])),hit_rate=float(np.mean([int(r['evidence_hit']) for r in g]))) for (t,m),g in groups.items()]
    with (out/'summary.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=summary[0]); w.writeheader(); w.writerows(summary)
    (out/'metadata.json').write_text(json.dumps(dict(tokenizer='synthetic SentencePiece BPE, vocabulary 256, independent seed 777',test_per_seed=50,seeds=SEEDS,policy='frozen regex-reward-trained policies',llm_calls=0,adk_calls=0),indent=2))
    print(summary)
if __name__=='__main__': main()
