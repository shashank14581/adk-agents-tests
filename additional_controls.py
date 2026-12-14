"""Post-hoc synthetic controls, using the original held-out generator and reward.
No LLM, native AAK package or real-memory data. Validation selects threshold;
results are exploratory because this extension followed inspection of the pilot.
"""
import csv
from pathlib import Path
import numpy as np
from benchmark import Backend, Counter, SEEDS, BUDGETS, episodes, cosine, rank, reward


def rank_control(ep, backend, method):
    if method == 'tree':
        return rank(ep, backend, True)
    out = []
    for doc in ep.docs:
        root = cosine(ep.query, doc['root'])
        if root < .55:
            continue
        nodes = np.array([n.embedding for n in doc['tree'].nodes])
        if method == 'mean_pool':
            pooled = cosine(ep.query, nodes.mean(axis=0))
        elif method == 'max_node':
            pooled = max(cosine(ep.query, n) for n in nodes)
        else:
            raise ValueError(method)
        out.append((.5 * root + .5 * pooled, doc))
    return sorted(out, key=lambda x: (-x[0], x[1]['id']))


def prepare(ep, backend, method, counter):
    ranked = rank_control(ep, backend, method)
    scores = np.array([s for s, _ in ranked])
    costs = np.array([counter('\n\n'.join(d['text'] for _, d in ranked[:k])) for k in BUDGETS])
    hits = np.array([int(ep.gold in [d['id'] for _, d in ranked[:k]]) for k in BUDGETS])
    return scores, costs, hits


def choose(scores, threshold):
    # Retrieve all near-best candidates, round up to the next allowed budget.
    desired = int(np.sum(scores[:6] >= scores[0] - threshold))
    return next(i for i,k in enumerate(BUDGETS) if k >= desired)


def main():
    backend = Backend('offline')
    counter = Counter('regex', Path('.'))
    thresholds = np.linspace(0, .4, 81)
    rows = []
    for seed in SEEDS:
        val, test = [episodes(seed, split, n, backend) for split,n in [(1,200),(2,400)]]
        for method in ('tree', 'mean_pool', 'max_node'):
            v = [prepare(e, backend, method, counter) for e in val]
            t = [prepare(e, backend, method, counter) for e in test]
            def score(th):
                return np.mean([reward(h[a], c[a]) for s,c,h in v for a in [choose(s, th)]])
            threshold = max(thresholds, key=score)
            for ep,(s,c,h) in zip(test,t):
                for mode,a in [(f'fixed_k{k}',i) for i,k in enumerate(BUDGETS)] + [('threshold', choose(s,threshold))]:
                    rows.append(dict(seed=seed,episode=ep.episode_id,ranking=method,mode=mode,k=BUDGETS[a],tokens=int(c[a]),hit=int(h[a]),utility=float(reward(h[a],c[a])),threshold=float(threshold) if mode=='threshold' else ''))
    output = Path('controls'); output.mkdir(exist_ok=True)
    with (output/'per_query.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
    summary=[]
    for method in ('tree','mean_pool','max_node'):
        for mode in [f'fixed_k{k}' for k in BUDGETS]+['threshold']:
            group=[r for r in rows if r['ranking']==method and r['mode']==mode]
            summary.append(dict(ranking=method,mode=mode,n=len(group),mean_tokens=float(np.mean([r['tokens'] for r in group])),hit_rate=float(np.mean([r['hit'] for r in group])),mean_k=float(np.mean([r['k'] for r in group])),utility=float(np.mean([r['utility'] for r in group]))))
    with (output/'summary.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=summary[0]);w.writeheader();w.writerows(summary)
    print((output/'summary.csv').read_text())


if __name__=='__main__':
    main()
