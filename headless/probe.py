import sys, glob, json, numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold

files = sorted(glob.glob('emb_seed*.npz'), key=lambda f: int(f[8:-4]))
E = np.concatenate([np.load(f, allow_pickle=True)['E'] for f in files])
M = np.concatenate([np.load(f, allow_pickle=True)['meta'] for f in files])
E = E / np.linalg.norm(E, axis=1, keepdims=True)
task, seed, idx, pert, sev = M[:, 0], M[:, 1].astype(int), M[:, 2].astype(int), M[:, 3], M[:, 4].astype(int)
clean = (pert == 'blur') & (sev == 0)
group = seed * 1000 + idx

# label per task: what the prompt had to decide
targets = {
    'count':   ('count',   M[:, 7].astype(int)),
    'spatial': ('side',    M[:, 8]),
    'attr':    ('colour',  M[:, 5]),
    'attr_s':  ('shape',   M[:, 6]),
}
PERTS = ['blur', 'noise', 'lowlight', 'contrast', 'occlusion', 'pixelate']
out = {'n_seeds': len(files)}
CC=float(sys.argv[1]) if len(sys.argv)>1 else 1.0
rng=np.random.default_rng(0)
def boot(h,g):
    ug=np.unique(g); per={u:h[g==u].mean() for u in ug}; a=np.array([per[u] for u in ug])
    b=[a[rng.integers(0,len(a),len(a))].mean() for _ in range(2000)]
    return [float(np.percentile(b,2.5)),float(np.percentile(b,97.5))]
for key, (name, y) in targets.items():
    t = 'attr' if key == 'attr_s' else key
    sel = task == t
    Xs, ys, gs, cs, ps, vs = E[sel], y[sel], group[sel], clean[sel], pert[sel], sev[sel]
    pc = M[sel, 9].astype(int)
    n_scenes = len(set(gs))
    for mode in ['clean_train', 'mixed_train']:
        hit = np.zeros(len(ys), dtype=float)
        for tr, te in GroupKFold(5).split(Xs, ys, gs):
            trm = tr[cs[tr]] if mode == 'clean_train' else tr
            clf = LogisticRegression(C=CC, max_iter=3000).fit(Xs[trm], ys[trm])
            hit[te] = clf.predict(Xs[te]) == ys[te]
        res = {'clean': hit[cs].mean(), 'clean_ci': boot(hit[cs],gs[cs]), 'pert_ci': boot(hit[~cs],gs[~cs])}
        for p in PERTS:
            for s in range(1, 5):
                m = (ps == p) & (vs == s)
                res[f'{p}{s}'] = hit[m].mean()
        res['perturbed_mean'] = hit[~cs].mean()
        out[f'{name}/{mode}'] = res
    _, cnt = np.unique(ys[cs], return_counts=True)
    out[f'{name}/majority'] = cnt.max() / cnt.sum()
    out[f'{name}/n_scenes'] = n_scenes
    if key != 'attr_s':
        out[f'{t}/prompt_clean'] = pc[cs].mean(); out[f'{t}/prompt_clean_ci']=boot(pc[cs].astype(float),gs[cs])
        out[f'{t}/prompt_perturbed'] = pc[~cs].mean()
json.dump(out, open(f'probe_bootstrap_C{CC:g}.json', 'w'), indent=1, default=float)
for k, v in out.items():
    if isinstance(v, dict):
        print(f"{k:24s} clean {v['clean']:.3f} {v['clean_ci'][0]:.2f}-{v['clean_ci'][1]:.2f}  perturbed {v['perturbed_mean']:.3f}  sev4: " +
              ' '.join(f"{p[:4]} {v[p+'4']:.2f}" for p in PERTS))
    else:
        print(f'{k:24s} {v}')
