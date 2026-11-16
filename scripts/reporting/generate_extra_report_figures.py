#!/usr/bin/env python3
"""
Generate additional high-impact publication graphs for CS572 Progress Report & Presentation:
1. fig7_timeseries_tracking_error.png: 4-way time series of tracking error e(t) (Proposed vs Baseline)
2. fig8_racetrack_braking_dynamics.png: Square racetrack speed profile and corner anticipation
3. fig9_dwell_precision_distribution.png: Dwell rate distribution across horizons (<1cm, <2cm, <5cm)
"""
import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

plt.style.use('seaborn-v0_8-whitegrid' if 'seaborn-v0_8-whitegrid' in plt.style.available else 'default')
plt.rcParams['font.sans-serif'] = ['DejaVu Sans', 'Arial', 'Helvetica']
plt.rcParams['axes.edgecolor'] = '#cccccc'
plt.rcParams['axes.linewidth'] = 0.8

OUT_DIR = '/Users/sehwanhong/Documents/Education/KAIST-PhD/2026-Fall/CS572/progress-report/figures'
os.makedirs(OUT_DIR, exist_ok=True)

# --------------------------------------------------------------------------
# FIG 7: Time-Series Tracking Error Comparison Across 4 Trajectories
# --------------------------------------------------------------------------
print("Generating Fig 7: Time-series tracking error...")
trajs = [
    ('figure_eight_nominal', 'Figure-8 (Nominal Lemniscate)'),
    ('circle_orbit', 'Circle Orbit (Constant Curvature)'),
    ('racetrack', 'Racetrack (Square 90° Corners)'),
    ('helix_3d', '3D Helix (3D Corkscrew)')
]

fig, axes = plt.subplots(2, 2, figsize=(14, 8), dpi=300)
axes = axes.flatten()

for i, (tid, tname) in enumerate(trajs):
    ax = axes[i]
    df_base = pd.read_csv(f'results/trajectories/multi_traj/{tid}_0p_s0.csv')
    df_look = pd.read_csv(f'results/trajectories/multi_traj/{tid}_2p_s0.csv')
    
    t = df_look['t']
    e_base = df_base['pos_error'] * 100.0
    e_look = df_look['pos_error'] * 100.0
    
    ax.plot(t, e_base, color='#757575', linewidth=1.8, alpha=0.8, label=f'Baseline N=0 (Mean: {e_base.mean():.2f}cm)')
    ax.plot(t, e_look, color='#1565C0', linewidth=2.3, alpha=0.95, label=f'Proposed N=2 (Mean: {e_look.mean():.2f}cm)')
    
    ax.axhline(2.0, color='#D32F2F', linestyle='--', linewidth=1.2, alpha=0.7, label='2cm Precision Threshold')
    
    ax.set_title(tname, fontsize=12, fontweight='bold', pad=8)
    ax.set_xlabel('Flight Time (s)', fontsize=10, fontweight='bold')
    ax.set_ylabel('Position Error (cm)', fontsize=10, fontweight='bold')
    ax.set_xlim(0, 5.0)
    ax.set_ylim(0, 5.5)
    ax.legend(loc='upper right', fontsize=9, frameon=True)
    ax.grid(True, linestyle=':', alpha=0.6)

plt.tight_layout()
fig7_path = os.path.join(OUT_DIR, 'fig7_timeseries_tracking_error.png')
plt.savefig(fig7_path, bbox_inches='tight')
plt.close()
print(f"Saved: {fig7_path}")

# --------------------------------------------------------------------------
# FIG 8: Square Racetrack Speed Profile & Proactive Corner Braking
# --------------------------------------------------------------------------
print("Generating Fig 8: Racetrack braking dynamics...")
df_race_look = pd.read_csv('results/trajectories/multi_traj/racetrack_2p_s0.csv')
df_race_base = pd.read_csv('results/trajectories/multi_traj/racetrack_0p_s0.csv')

# Estimate instantaneous speed
vx_l = np.gradient(df_race_look['pos_x'], df_race_look['t'])
vy_l = np.gradient(df_race_look['pos_y'], df_race_look['t'])
speed_look = np.sqrt(vx_l**2 + vy_l**2)

vx_b = np.gradient(df_race_base['pos_x'], df_race_base['t'])
vy_b = np.gradient(df_race_base['pos_y'], df_race_base['t'])
speed_base = np.sqrt(vx_b**2 + vy_b**2)

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5.5), dpi=300)

# Left: 2D Path with corner highlights
ax1.plot(df_race_look['target_x'], df_race_look['target_y'], 'k--', linewidth=1.5, alpha=0.4, label='Target Racetrack Path')
ax1.plot(df_race_base['pos_x'], df_race_base['pos_y'], color='#757575', linewidth=2.0, alpha=0.8, label='Baseline N=0 (Overshoots Corners)')
ax1.plot(df_race_look['pos_x'], df_race_look['pos_y'], color='#1565C0', linewidth=2.5, alpha=0.95, label='Proposed N=2 (Tight Banking)')

# Mark corner vertices
corners_x = [0.355, 0.355, -0.355, -0.355, 0.355]
corners_y = [0.355, -0.355, -0.355, 0.355, 0.355]
ax1.scatter(corners_x[:4], corners_y[:4], color='#D32F2F', s=120, marker='s', zorder=5, label='90° Sharp Corners')

ax1.set_title('(a) Racetrack 2D Flight Trajectory', fontsize=12, fontweight='bold')
ax1.set_xlabel('X Position (m)', fontsize=10, fontweight='bold')
ax1.set_ylabel('Y Position (m)', fontsize=10, fontweight='bold')
ax1.axis('equal')
ax1.legend(loc='lower left', fontsize=9, frameon=True)
ax1.grid(True, linestyle=':', alpha=0.6)

# Right: Speed Profile over Time showing deceleration into corners
ax2.plot(df_race_look['t'], speed_base, color='#757575', linewidth=1.8, alpha=0.8, label='Baseline Speed (Late Braking)')
ax2.plot(df_race_look['t'], speed_look, color='#1565C0', linewidth=2.3, alpha=0.95, label='Proposed Speed (Proactive Braking)')

# Highlight corner arrival times (at approx t = 1.0s, 2.0s, 3.0s, 4.0s)
for ct in [1.0, 2.0, 3.0, 4.0]:
    ax2.axvline(ct, color='#D32F2F', linestyle=':', alpha=0.6)
    ax2.text(ct, 0.92, 'Corner', color='#D32F2F', fontsize=8.5, ha='center', fontweight='bold',
             bbox=dict(boxstyle='round,pad=0.2', facecolor='#FFEBEE', edgecolor='#EF9A9A', alpha=0.8))

ax2.set_title('(b) Speed Profile & Proactive Deceleration', fontsize=12, fontweight='bold')
ax2.set_xlabel('Flight Time (s)', fontsize=10, fontweight='bold')
ax2.set_ylabel('Speed ||v|| (m/s)', fontsize=10, fontweight='bold')
ax2.set_xlim(0, 5.0)
ax2.set_ylim(0, 1.05)
ax2.legend(loc='upper right', fontsize=9, frameon=True)
ax2.grid(True, linestyle=':', alpha=0.6)

plt.tight_layout()
fig8_path = os.path.join(OUT_DIR, 'fig8_racetrack_braking_dynamics.png')
plt.savefig(fig8_path, bbox_inches='tight')
plt.close()
print(f"Saved: {fig8_path}")

# --------------------------------------------------------------------------
# FIG 9: Dwell Rate Precision Distribution Across Horizons
# --------------------------------------------------------------------------
print("Generating Fig 9: Dwell precision distribution...")
df_mat = pd.read_csv('results/matrix_ablation_3seed_summary.csv')
df_exp = df_mat[df_mat['rew_name'] == 'exponential']

n_grp = df_exp.groupby('N').agg({
    'dwell_1cm_pct_mean': 'mean',
    'dwell_1cm_pct_std': 'mean',
    'dwell_2cm_pct_mean': 'mean',
    'dwell_2cm_pct_std': 'mean',
    'dwell_5cm_pct_mean': 'mean',
    'dwell_5cm_pct_std': 'mean'
}).reset_index()

fig, ax = plt.subplots(figsize=(10, 5.2), dpi=300)

x = np.arange(len(n_grp))
width = 0.25

b1 = ax.bar(x - width, n_grp['dwell_1cm_pct_mean'], width, yerr=n_grp['dwell_1cm_pct_std'], capsize=4,
            label='< 1cm Dwell (Ultra Precision)', color='#0D47A1', alpha=0.9, edgecolor='black', linewidth=0.8)
b2 = ax.bar(x, n_grp['dwell_2cm_pct_mean'], width, yerr=n_grp['dwell_2cm_pct_std'], capsize=4,
            label='< 2cm Dwell (High Precision)', color='#1976D2', alpha=0.85, edgecolor='black', linewidth=0.8)
b3 = ax.bar(x + width, n_grp['dwell_5cm_pct_mean'], width, yerr=n_grp['dwell_5cm_pct_std'], capsize=4,
            label='< 5cm Dwell (Nominal Envelope)', color='#64B5F6', alpha=0.8, edgecolor='black', linewidth=0.8)

ax.set_xticks(x)
ax.set_xticklabels([f'N={int(n)} ({(int(n)*50)}ms Preview)' if n > 0 else 'N=0 (Baseline)' for n in n_grp['N']], 
                   fontsize=11, fontweight='bold')
ax.set_ylabel('Flight Time Percentage (%)', fontsize=11, fontweight='bold')
ax.set_title('Trajectory Precision Dwell Rate by Lookahead Horizon (Exponential Reward)', fontsize=12, fontweight='bold')
ax.set_ylim(0, 115)
ax.legend(loc='upper left', fontsize=10, frameon=True)
ax.grid(True, axis='y', linestyle=':', alpha=0.6)

# Value annotations on < 2cm
for bar in b2:
    y = bar.get_height()
    ax.text(bar.get_x() + bar.get_width()/2, y + 1.8, f"{y:.1f}%", ha='center', va='bottom', fontsize=10, fontweight='bold', color='#0D47A1')

plt.tight_layout()
fig9_path = os.path.join(OUT_DIR, 'fig9_dwell_precision_distribution.png')
plt.savefig(fig9_path, bbox_inches='tight')
plt.close()
print(f"Saved: {fig9_path}")

print("All extra graphs successfully generated!")
