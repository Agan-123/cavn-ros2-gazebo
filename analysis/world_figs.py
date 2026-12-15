import json, numpy as np, pandas as pd, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
import matplotlib.image as mpimg, sys
S = sys.argv[1]; OUT = '/home/claude/paper/figs/'
plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 7.5, 'savefig.dpi': 300})
L = pd.read_csv(S + '/log.csv'); path = np.loadtxt(S + '/global_path.csv', delimiter=',')
ov = mpimg.imread(S + '/obs_overview_002.jpg'); top = mpimg.imread(S + '/obs_top_050.jpg')
def px(x, y): return 800 + (x - 6) * 97.6, 200 - y * 97.6
fig = plt.figure(figsize=(7.1, 4.25))
ax1 = fig.add_axes([0.0, 0.33, 0.46, 0.67]); ax1.imshow(ov[60:700, 0:1100]); ax1.axis('off')
ax1.text(0.01, 0.98, '(a)', transform=ax1.transAxes, fontsize=8, fontweight='bold', va='top', color='k', bbox=dict(fc='w', ec='none', pad=1))
for lab, (u, v) in {'A': (300, 560), 'B': (520, 380), 'C': (700, 260), 'D': (770, 170)}.items():
    ax1.text(u, v - 60, lab, fontsize=8, fontweight='bold', color='w', ha='center', va='center', bbox=dict(fc='#00798c', ec='none', boxstyle='round,pad=0.25'))
ax1.annotate('robot', xy=(275, 595), xytext=(120, 470), fontsize=7, color='w', arrowprops=dict(arrowstyle='->', color='w', lw=0.8))
# camera frames
ax2 = fig.add_axes([0.48, 0.33, 0.52, 0.67]); ax2.axis('off')
for i, z in enumerate('ABCD'):
    a = fig.add_axes([0.485 + (i % 2) * 0.258, 0.665 - (i // 2) * 0.33, 0.25, 0.30])
    a.imshow(mpimg.imread(S + f'/cam_{z}.png')); a.set_xticks([]); a.set_yticks([])
    q = json.load(open(S + f'/cam_{z}.json'))
    xs = {'A': 1.6, 'B': 4.0, 'C': 7.2, 'D': 9.6}[z]; r = L.iloc[(L.gx - xs).abs().argmin()]
    a.set_title(f'{z}: μ={q["mu"]:.0f}, ORB {q["n_kp"]}, inliers {q["n_in"]}, c̄={r.cbar:.2f}', fontsize=5.6, pad=2)
    if i == 0: a.text(-0.02, 1.2, '(b)', transform=a.transAxes, fontsize=8, fontweight='bold')
ax3 = fig.add_axes([0.0, 0.0, 1.0, 0.31]); ax3.imshow(top); ax3.axis('off')
u, v = px(path[:, 0], path[:, 1]); ax3.plot(u, v, '--', color='#30638e', lw=1.0, label='A* global path')
m = L.t <= 50.0; u, v = px(L.gx[m], L.gy[m]); ax3.plot(u, v, color='#d1495b', lw=1.2, label='robot path (CAVN, this run)')
for z, x in {'A': 1.0, 'B': 4.5, 'C': 7.5, 'D': 11.6}.items():
    uu, vv = px(x, 1.55); ax3.text(uu, vv, f'zone {z}', ha='center', fontsize=7, fontweight='bold', color='#222')
uu, vv = px(10.3, -1.0); ax3.annotate('crossing box', xy=px(10.3, -0.6), xytext=(uu + 140, vv + 60), fontsize=6.5, arrowprops=dict(arrowstyle='->', lw=0.7))
ax3.legend(loc='lower left', fontsize=6, frameon=True, framealpha=0.85)
ax3.text(0.005, 0.95, '(c)', transform=ax3.transAxes, fontsize=8, fontweight='bold', va='top', bbox=dict(fc='w', ec='none', pad=1))
fig.savefig(OUT + 'fig_world.png', bbox_inches='tight', pad_inches=0.02)
print('ok')
