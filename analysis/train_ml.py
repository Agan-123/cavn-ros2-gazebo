#!/usr/bin/env python3
"""Learned hazard/confidence estimator for CAVN.
Label: hazard within the next H seconds = footprint clearance (ground truth) < GAP_THR.
Features: causal on-board signals only (camera statistics, ORB tracking, lidar, odometry).
Evaluation: grouped 5-fold cross-validation by trial (no leakage between runs).
Usage: python3 train_ml.py RESULTS_DIR OUT_DIR"""
import glob, json, os, sys
import numpy as np, pandas as pd
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score, average_precision_score, brier_score_loss, roc_curve
from sklearn.inspection import permutation_importance

R, OUT = sys.argv[1], sys.argv[2]; os.makedirs(OUT, exist_ok=True)
H, DT = 2.0, 0.1
VIS = ['mu', 'sd', 'lap_log', 'n_kp', 'n_in']
RNG = ['front_d', 'scan_min', 'valid_front', 'dscan']
MOT = ['v_odom', 'w_odom']
ALL = VIS + RNG + MOT
def build(GAP_THR):
  frames = []
  for i, d in enumerate(sorted(glob.glob(os.path.join(R, 'trials', '*')))):
    f = os.path.join(d, 'log.csv')
    if not os.path.exists(f) or 'cavn_ml' in d: continue
    L = pd.read_csv(f)
    if len(L) < 30: continue
    gap = np.minimum(L.gap_static.values, L.gap_mover.values)
    k = int(H / DT); n = len(L)
    fut = np.array([gap[j + 1:j + 1 + k].min() if j + 1 < n else gap[-1] for j in range(n)])
    L['y'] = (fut < GAP_THR).astype(int); L['trial'] = i; L['mode'] = os.path.basename(d).split('_s')[0]
    L = L.iloc[:max(n - k, 1)]       # drop the tail without a full horizon
    frames.append(L)
  D = pd.concat(frames, ignore_index=True)
  return D.replace([np.inf, -np.inf], np.nan).dropna(subset=ALL)
# smallest pre-declared threshold giving >= 3 % positives (keeps the task non-degenerate)
for GAP_THR in (0.10, 0.15, 0.20, 0.25, 0.30):
    D = build(GAP_THR)
    if D.y.mean() >= 0.03: break
print('samples', len(D), 'trials', D.trial.nunique(), 'positives', int(D.y.sum()), 'prevalence %.3f' % D.y.mean())
X, y, g = D[ALL].values, D.y.values, D.trial.values

def models():
    return {'logreg': LogisticRegression(max_iter=2000, class_weight='balanced', C=1.0),
            'mlp': MLPClassifier(hidden_layer_sizes=(16, 16), alpha=1e-3, max_iter=600, early_stopping=True, random_state=0),
            'gbt': HistGradientBoostingClassifier(max_iter=200, learning_rate=0.08, random_state=0)}

def cv_scores(cols, name):
    Xs = D[cols].values; res = {}
    oof = {m: np.full(len(D), np.nan) for m in models()}
    for tr, te in GroupKFold(n_splits=5).split(Xs, y, g):
        sc = StandardScaler().fit(Xs[tr])
        for m, clf in models().items():
            clf.fit(sc.transform(Xs[tr]), y[tr]); oof[m][te] = clf.predict_proba(sc.transform(Xs[te]))[:, 1]
    for m, p in oof.items():
        res[m] = dict(auroc=float(roc_auc_score(y, p)), auprc=float(average_precision_score(y, p)), brier=float(brier_score_loss(y, p)))
    return res, oof

results = {}; curves = {}
for name, cols in [('vision', VIS), ('range', RNG), ('all', ALL)]:
    r, oof = cv_scores(cols, name); results[name] = r
    for m in oof: curves[(name, m)] = oof[m]
    print(name, json.dumps(r))
# hand-designed baselines (no training)
base = {'heuristic_1-cbar': 1 - D.cbar.values, 'heuristic_1-c_raw': 1 - D.c_raw.values,
        'range_inverse_front_d': 1.0 / (D.front_d.values + 0.05)}
results['baselines'] = {k: dict(auroc=float(roc_auc_score(y, v)), auprc=float(average_precision_score(y, v))) for k, v in base.items()}
print('baselines', json.dumps(results['baselines']))
results['data'] = dict(samples=int(len(D)), trials=int(D.trial.nunique()), positives=int(D.y.sum()), prevalence=float(D.y.mean()),
                       horizon_s=H, gap_thr_m=GAP_THR, by_mode=D.groupby('mode').y.agg(['count', 'mean']).round(4).to_dict())

# deployable model: MLP on all features, trained on all data
sc = StandardScaler().fit(X)
mlp = MLPClassifier(hidden_layer_sizes=(16, 16), alpha=1e-3, max_iter=600, early_stopping=True, random_state=0).fit(sc.transform(X), y)
lr = LogisticRegression(max_iter=2000, class_weight='balanced').fit(sc.transform(X), y)
pick = 'mlp' if results['all']['mlp']['auroc'] >= results['all']['logreg']['auroc'] else 'logreg'
if pick == 'mlp':
    Ws = [w.T.tolist() for w in mlp.coefs_]; bs = [b.tolist() for b in mlp.intercepts_]
    Ws[-1] = Ws[-1][0]; bs[-1] = bs[-1][0]
else:
    Ws = [lr.coef_[0].tolist()]; bs = [float(lr.intercept_[0])]
model = dict(kind=pick, feats=ALL, mean=sc.mean_.tolist(), std=sc.scale_.tolist(), W=Ws, b=bs, horizon_s=H, gap_thr=GAP_THR)
os.makedirs(os.path.join(OUT, 'model'), exist_ok=True)
json.dump(model, open(os.path.join(OUT, 'model', 'cavn_ml.json'), 'w'))
# check numpy forward pass == sklearn
def fwd(x):
    h = (x - np.array(model['mean'])) / np.array(model['std'])
    for Wt, b in zip(model['W'][:-1], model['b'][:-1]): h = np.maximum(np.array(Wt) @ h + np.array(b), 0)
    z = float(np.array(model['W'][-1]) @ h + model['b'][-1]); return 1 / (1 + np.exp(-z))
ref = (mlp if pick == 'mlp' else lr).predict_proba(sc.transform(X[:50]))[:, 1]
results['export_check_maxabs'] = float(np.max(np.abs(np.array([fwd(x) for x in X[:50]]) - ref)))
results['deployed'] = pick
# logistic coefficients (interpretable)
results['logreg_coef'] = dict(zip(ALL, np.round(lr.coef_[0], 3).tolist()))
pi = permutation_importance(HistGradientBoostingClassifier(max_iter=200, learning_rate=0.08, random_state=0).fit(X, y), X, y,
                            n_repeats=5, random_state=0, scoring='roc_auc')
results['perm_importance_gbt'] = dict(zip(ALL, np.round(pi.importances_mean, 4).tolist()))
json.dump(results, open(os.path.join(OUT, 'ml_results.json'), 'w'), indent=1)

# figures
plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 8, 'axes.spines.top': False, 'axes.spines.right': False,
                     'savefig.dpi': 300, 'axes.grid': True, 'grid.alpha': 0.25})
fig, axs = plt.subplots(1, 2, figsize=(7.0, 2.6), gridspec_kw=dict(wspace=0.95))
ax = axs[0]
for (name, m), c, lab in [(('all', 'mlp'), '#30638e', 'MLP, all features'), (('all', 'logreg'), '#00798c', 'Logistic, all features'),
                          (('vision', 'mlp'), '#edae49', 'MLP, camera only'), (('range', 'mlp'), '#8d8d8d', 'MLP, lidar only')]:
    fpr, tpr, _ = roc_curve(y, curves[(name, m)]); ax.plot(fpr, tpr, color=c, lw=1.1, label=f'{lab} ({results[name][m]["auroc"]:.2f})')
fpr, tpr, _ = roc_curve(y, base['heuristic_1-cbar']); ax.plot(fpr, tpr, color='#d1495b', lw=1.1, ls='--', label=f'Heuristic 1−c̄ ({results["baselines"]["heuristic_1-cbar"]["auroc"]:.2f})')
ax.plot([0, 1], [0, 1], 'k:', lw=0.6); ax.set_xlabel('false-positive rate'); ax.set_ylabel('true-positive rate')
ax.set_title(f'Hazard within {H:.0f} s (clearance < {GAP_THR*100:.0f} cm), grouped 5-fold CV', fontsize=7.5); ax.legend(fontsize=6, loc='upper center', bbox_to_anchor=(0.5, -0.22), ncol=2, frameon=False)
ax = axs[1]
NICE = dict(scan_min='nearest lidar return', valid_front='valid lidar fraction (front)', front_d='free distance ahead', mu='image mean intensity', dscan='closing rate (lidar)', sd='image contrast', v_odom='forward speed', w_odom='yaw rate', n_in='RANSAC inliers', lap_log='sharpness (log Laplacian)', n_kp='ORB keypoints')
imp = pd.Series(results['perm_importance_gbt']).sort_values()
ax.barh([NICE[k] for k in imp.index], imp.values, color=['#edae49' if k in VIS else '#8d8d8d' if k in RNG else '#00798c' for k in imp.index])
ax.set_xlabel('permutation importance (drop in AUROC)'); ax.set_title('Which signals the model relies on', fontsize=7.5); ax.tick_params(axis='y', labelsize=6.5)
fig.tight_layout(); fig.savefig(os.path.join(OUT, 'fig_ml.png'), bbox_inches='tight', pad_inches=0.03)
print(json.dumps({k: results[k] for k in ['deployed', 'export_check_maxabs', 'logreg_coef', 'perm_importance_gbt']}, indent=1))
