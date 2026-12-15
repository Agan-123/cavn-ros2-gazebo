#!/usr/bin/env python3
"""Offline analysis of CAVN Gazebo trials -> tables (JSON/CSV) and paper figures.
Usage: python3 analyze.py RESULTS_DIR OUT_DIR"""
import glob, json, os, sys, math
import numpy as np, pandas as pd
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle, Circle
from scipy import stats

R, OUT = sys.argv[1], sys.argv[2]
os.makedirs(OUT, exist_ok=True)
plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 8, 'axes.titlesize': 8.5, 'axes.labelsize': 8,
                     'legend.fontsize': 7, 'xtick.labelsize': 7, 'ytick.labelsize': 7, 'axes.spines.top': False,
                     'axes.spines.right': False, 'savefig.dpi': 300, 'axes.grid': True, 'grid.alpha': 0.25, 'grid.linewidth': 0.5})
MODES = ['fixed', 'stopcap', 'cavn', 'cavn_ml', 'explore']
LABEL = {'fixed': 'B0 Fixed speed', 'stopcap': 'A1 Stop-distance cap', 'cavn': 'B1 CAVN (heuristic)',
         'cavn_ml': 'B2 CAVN-ML', 'explore': 'E Random-speed (data)'}
COL = {'fixed': '#d1495b', 'stopcap': '#edae49', 'cavn': '#00798c', 'cavn_ml': '#30638e', 'explore': '#8d8d8d'}
ZN = {'A_lit_textured': 'A: lit,\ntextured', 'B_dark_textured': 'B: dark,\ntextured', 'C_dark_featureless': 'C: dark,\nplain walls',
      'D_lit_dynamic': 'D: lit,\ncrossing box'}

# ---------------- load ----------------
trials = []
for d in sorted(glob.glob(os.path.join(R, 'trials', '*'))):
    sj = os.path.join(d, 'summary.json')
    if not os.path.exists(sj):
        continue
    s = json.load(open(sj)); s['dir'] = d
    lf = os.path.join(d, 'log.csv')
    s['log'] = pd.read_csv(lf) if os.path.exists(lf) else None
    trials.append(s)
print('trials loaded:', len(trials))
W = None
for c in glob.glob('/tmp/cavn_world/obstacles.json') + glob.glob(os.path.join(R, '..', 'obstacles.json')):
    W = json.load(open(c))
if W is None:
    import subprocess
    subprocess.run([sys.executable, os.path.join(os.path.dirname(__file__), '..', 'scripts', 'gen_world.py'), '--out', '/tmp/cavn_world', '--observer', '0'], capture_output=True)
    W = json.load(open('/tmp/cavn_world/obstacles.json'))

# ---------------- summary table ----------------
FINISH_X = 11.75     # finish line (same for every trial); metrics are computed up to the crossing
def episodes(mask):
    return int(np.sum(np.diff(np.concatenate([[0], mask.astype(int)])) == 1))
rows = []
for s in trials:
    L = s['log']
    if L is None or len(L) < 5: continue
    cross = np.where(L.gx.values >= FINISH_X)[0]
    ok = len(cross) > 0
    if ok: L = L.iloc[:cross[0] + 1]
    s['log'] = L
    gs, gm = L.gap_static.values, L.gap_mover.values; g = np.minimum(gs, gm)
    rows.append(dict(mode=s['mode'], seed=s['seed'], status='goal' if ok else 'fail', t_end=float(L.t.iloc[-1]),
                     path_len=float(np.sum(np.hypot(np.diff(L.gx), np.diff(L.gy)))), mean_v=float(L.v_odom.mean()),
                     min_gap=float(g.min()), min_gap_mover=float(gm.min()), min_gap_static=float(gs.min()),
                     contacts=episodes(g <= 0.005), contacts_mover=episodes(gm <= 0.005), contacts_static=episodes(gs <= 0.005),
                     near_miss=episodes(g < 0.10), contact_time=float((g <= 0.005).sum() * 0.1),
                     n_recover=int(np.sum(np.diff(np.concatenate([[0], L.recovering.values])) == 1)),
                     time_stop=float((L.state == 'stop').sum() * 0.1), time_degraded=float((L.state == 'degraded').sum() * 0.1),
                     wall_s=float(L.wall.iloc[-1]), mover_blocked=s.get('mover_blocked', 0)))
T = pd.DataFrame(rows)
T.to_csv(os.path.join(OUT, 'trials.csv'), index=False)

def ci_wilson(k, n, z=1.96):
    if n == 0: return (np.nan, np.nan)
    p = k / n; d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d; h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (max(0, c - h), min(1, c + h))

agg = {}
for m in MODES:
    t = T[T['mode'] == m]
    if len(t) == 0: continue
    ok = t['status'] == 'goal'; hit = t['contacts'] > 0
    agg[m] = dict(n=int(len(t)), success=int(ok.sum()), success_ci=ci_wilson(int(ok.sum()), len(t)),
                  runs_with_contact=int(hit.sum()), contact_ci=ci_wilson(int(hit.sum()), len(t)),
                  contacts_total=int(t['contacts'].sum()), contacts_mover=int(t['contacts_mover'].sum()),
                  contacts_static=int(t['contacts_static'].sum()), near_miss_mean=float(t['near_miss'].mean()),
                  t_goal_med=float(t.loc[ok, 't_end'].median()) if ok.any() else np.nan,
                  t_goal_iqr=[float(t.loc[ok, 't_end'].quantile(.25)), float(t.loc[ok, 't_end'].quantile(.75))] if ok.any() else [np.nan, np.nan],
                  t_goal_mean=float(t.loc[ok, 't_end'].mean()) if ok.any() else np.nan,
                  t_goal_sd=float(t.loc[ok, 't_end'].std()) if ok.sum() > 1 else np.nan,
                  mean_v=float(t['mean_v'].mean()), min_gap_med=float(t['min_gap'].median()),
                  min_gap_mover_med=float(t['min_gap_mover'].median()), min_gap_mean=float(t['min_gap'].mean()),
                  min_gap_sd=float(t['min_gap'].std()), time_stop_mean=float(t['time_stop'].mean()),
                  time_degraded_mean=float(t['time_degraded'].mean()), n_recover_mean=float(t['n_recover'].mean()),
                  rtf=float((t['t_end'] / t['wall_s']).mean()))
tests = {}
def mw(a, b, col):
    x = T[T['mode'] == a][col].dropna(); y = T[T['mode'] == b][col].dropna()
    if len(x) > 1 and len(y) > 1:
        r = stats.mannwhitneyu(x, y, alternative='two-sided'); return dict(U=float(r.statistic), p=float(r.pvalue))
def fisher(a, b):
    x = T[T['mode'] == a]; y = T[T['mode'] == b]
    if len(x) and len(y):
        tab = [[int((x.contacts > 0).sum()), int((x.contacts == 0).sum())], [int((y.contacts > 0).sum()), int((y.contacts == 0).sum())]]
        return dict(table=tab, p=float(stats.fisher_exact(tab)[1]))
for a, b in [('fixed', 'cavn'), ('fixed', 'stopcap'), ('stopcap', 'cavn'), ('fixed', 'cavn_ml'), ('cavn', 'cavn_ml')]:
    tests[f'{a}_vs_{b}'] = dict(t_end=mw(a, b, 't_end'), min_gap=mw(a, b, 'min_gap'), min_gap_mover=mw(a, b, 'min_gap_mover'),
                                contact_runs=fisher(a, b))

# zone-wise statistics from logs
zone_rows = []
for s in trials:
    L = s['log']
    if L is None: continue
    for z, g in L.groupby('zone'):
        zone_rows.append(dict(mode=s['mode'], seed=s['seed'], zone=z, v=g.v_odom.mean(), cbar=g.cbar.mean(), c_p=g.c_p.mean(),
                              c_l=g.c_l.mean(), mu=g.mu.mean(), n_kp=g.n_kp.mean(), n_in=g.n_in.mean(), q_e=g.q_e.mean(),
                              q_n=g.q_n.mean(), rho=g.rho.mean(), time=len(g) * 0.1, gap=np.minimum(g.gap_static, g.gap_mover).min()))
Z = pd.DataFrame(zone_rows)
Z.to_csv(os.path.join(OUT, 'zones.csv'), index=False)
zone_tab = Z.groupby(['mode', 'zone']).mean(numeric_only=True).round(3).reset_index()
json.dump(dict(agg=agg, tests=tests, zone=zone_tab.to_dict(orient='records')), open(os.path.join(OUT, 'stats.json'), 'w'), indent=1, default=float)
print(json.dumps(agg, indent=1, default=float)); print(json.dumps(tests, indent=1, default=float))
print(zone_tab.to_string())

# ---------------- figures ----------------
def draw_map(ax, zones=True):
    for zn, (xa, xb) in W['zones'].items():
        if zones:
            col = {'A': '#fff7e0', 'B': '#d9d9d9', 'C': '#bdbdbd', 'D': '#fff7e0'}[zn[0]]
            ax.add_patch(Rectangle((xa, -W['half_width']), xb - xa, 2 * W['half_width'], color=col, zorder=0, lw=0))
            ax.text((xa + xb) / 2, W['half_width'] + 0.12, ZN.get(zn, zn).replace('\n', ' '), ha='center', va='bottom', fontsize=6.5)
    for o in W['obstacles']:
        if o['type'] == 'box':
            ax.add_patch(Rectangle((o['cx'] - o['sx'] / 2, o['cy'] - o['sy'] / 2), o['sx'], o['sy'], color='#444', zorder=3, lw=0))
        else:
            ax.add_patch(Circle((o['cx'], o['cy']), o['r'], color='#444', zorder=3))
    ax.add_patch(Rectangle((W['mover_x'] - 0.2, -0.85 - 0.2), 0.4, 1.7 + 0.4, fill=False, ls='--', ec='#e07b00', lw=0.8, zorder=2))
    ax.plot(0, 0, 'k^', ms=5, zorder=5); ax.plot(*W['goal'], 'k*', ms=8, zorder=5)
    ax.set_xlim(-1.15, 13.15); ax.set_ylim(-1.45, 1.75); ax.set_aspect('equal'); ax.grid(False)
    ax.set_xlabel('x [m]'); ax.set_ylabel('y [m]')

def save(fig, name):
    fig.savefig(os.path.join(OUT, name), bbox_inches='tight', pad_inches=0.03); plt.close(fig)

# Fig: trajectories
fig, axs = plt.subplots(2, 1, figsize=(7.0, 3.9), sharex=True)
for ax, m in zip(axs, ['fixed', 'cavn']):
    draw_map(ax)
    for s in trials:
        if s['mode'] != m or s['log'] is None: continue
        L = s['log']; ax.plot(L.gx, L.gy, color=COL[m], lw=0.7, alpha=0.8, zorder=4)
        g = np.minimum(L.gap_static, L.gap_mover); hit = g <= 0.005
        if hit.any(): ax.plot(L.gx[hit], L.gy[hit], 'x', color='k', ms=3, zorder=6)
    ax.set_title(f'{LABEL[m]}: {sum(1 for s in trials if s["mode"] == m)} runs   (× footprint contact,  orange dashed box: crossing-box lane)', loc='left', fontsize=7.5)
    if m == 'fixed': ax.set_xlabel('')
save(fig, 'fig_trajectories.png')

# Fig: speed & confidence vs x
bins = np.arange(0, 12.01, 0.25); xc = (bins[:-1] + bins[1:]) / 2
fig, axs = plt.subplots(2, 1, figsize=(3.5, 3.6), sharex=True)
for m in ['fixed', 'stopcap', 'cavn', 'cavn_ml']:
    Ls = [s['log'] for s in trials if s['mode'] == m and s['log'] is not None]
    if not Ls: continue
    prof = []
    for L in Ls:
        idx = np.digitize(L.gx, bins) - 1
        prof.append([L.v_odom[idx == i].mean() if (idx == i).any() else np.nan for i in range(len(xc))])
    prof = np.array(prof); mu = np.nanmean(prof, 0); lo, hi = np.nanpercentile(prof, 25, 0), np.nanpercentile(prof, 75, 0)
    axs[0].plot(xc, mu, color=COL[m], lw=1.1, label=LABEL[m]); axs[0].fill_between(xc, lo, hi, color=COL[m], alpha=0.15, lw=0)
    if m in ('cavn', 'cavn_ml'):
        cp = np.array([[L.cbar[(np.digitize(L.gx, bins) - 1) == i].mean() if ((np.digitize(L.gx, bins) - 1) == i).any() else np.nan for i in range(len(xc))] for L in Ls])
        axs[1].plot(xc, np.nanmean(cp, 0), color=COL[m], lw=1.1, label=f'{LABEL[m]}: filtered c̄')
        axs[1].fill_between(xc, np.nanpercentile(cp, 25, 0), np.nanpercentile(cp, 75, 0), color=COL[m], alpha=0.15, lw=0)
for ax in axs:
    for zn, (xa, xb) in W['zones'].items():
        if zn[0] in 'BC': ax.axvspan(max(xa, 0), xb, color='#000', alpha=0.06 if zn[0] == 'B' else 0.11, lw=0)
    for zn, (xa, xb) in W['zones'].items():
        axs[0].text((max(xa, 0) + min(xb, 12)) / 2, 0.285, zn[0], ha='center', fontsize=7, fontweight='bold')
axs[0].set_ylabel('speed [m/s]'); axs[0].set_ylim(0, 0.30); axs[0].legend(loc='lower left', ncol=2, fontsize=5.8, frameon=False)
axs[1].axhline(0.60, color='k', ls=':', lw=0.7); axs[1].axhline(0.25, color='k', ls='--', lw=0.7)
axs[1].text(0.1, 0.63, '$c_{nom}$', fontsize=6.5); axs[1].text(0.1, 0.28, '$c_{min}$', fontsize=6.5)
axs[1].set_ylabel('confidence'); axs[1].set_ylim(0, 1.02); axs[1].set_xlabel('distance along corridor x [m]')
axs[1].legend(loc='lower left', fontsize=5.8, frameon=False)
save(fig, 'fig_profiles.png')

# Fig: zone indicators (CAVN runs)
zc = Z[Z['mode'].isin(['cavn', 'fixed', 'stopcap'])]
if len(zc):
    fig, axs = plt.subplots(1, 3, figsize=(7.0, 1.9), gridspec_kw=dict(wspace=0.32))
    order = [z for z in W['zones'] if z in set(zc.zone)]
    for ax, (col, lab) in zip(axs, [('mu', 'mean image intensity (0–255)'), ('n_kp', 'ORB keypoints / frame'), ('rho', 'tracking health ρ')]):
        data = [zc[zc.zone == z][col].values for z in order]
        bp = ax.boxplot(data, widths=0.55, patch_artist=True, showfliers=False)
        for p, z in zip(bp['boxes'], order): p.set_facecolor({'A': '#fde9b3', 'B': '#bdbdbd', 'C': '#8c8c8c', 'D': '#fde9b3'}[z[0]])
        for med in bp['medians']: med.set_color('k')
        ax.set_xticks(range(1, len(order) + 1)); ax.set_xticklabels([{'A': 'A\nlit', 'B': 'B\ndark', 'C': 'C\nplain', 'D': 'D\nbox'}[z[0]] for z in order], fontsize=6)
        ax.set_title(lab)
    save(fig, 'fig_zone_indicators.png')

# Fig: outcome distributions
ms = [m for m in ['fixed', 'stopcap', 'cavn', 'cavn_ml'] if m in set(T['mode'])]
fig, axs = plt.subplots(1, 3, figsize=(7.0, 2.0), gridspec_kw=dict(wspace=0.35))
for ax, (col, lab) in zip(axs, [('t_end', 'time to finish [s]'), ('min_gap', 'min. gap, any obstacle [m]'), ('min_gap_mover', 'min. gap to crossing box [m]')]):
    for i, m in enumerate(ms):
        v = T[(T['mode'] == m) & ((T.status == 'goal') if col == 't_end' else True)][col].dropna().values
        ax.boxplot([v], positions=[i], widths=0.5, showfliers=False, medianprops=dict(color='k'))
        ax.scatter(i + np.random.default_rng(1).uniform(-0.12, 0.12, len(v)), v, s=7, color=COL[m], zorder=3)
    ax.set_xticks(range(len(ms))); ax.set_xticklabels([LABEL[m].split(' ')[0] for m in ms]); ax.set_title(lab)
    if col != 't_end': ax.axhline(0, color='k', lw=0.6)
save(fig, 'fig_outcomes.png')
print('figures done')
