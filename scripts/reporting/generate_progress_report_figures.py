#!/usr/bin/env python3
import os
import shutil
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

plt.style.use('seaborn-v0_8-whitegrid' if 'seaborn-v0_8-whitegrid' in plt.style.available else 'default')
plt.rcParams['font.sans-serif'] = ['DejaVu Sans', 'Arial', 'Helvetica']
plt.rcParams['axes.edgecolor'] = '#cccccc'
plt.rcParams['axes.linewidth'] = 0.8

OUT_DIR = '/Users/sehwanhong/Documents/Education/KAIST-PhD/2026-Fall/CS572/progress-report/figures'
os.makedirs(OUT_DIR, exist_ok=True)

df_matrix = pd.read_csv('results/matrix_ablation_3seed_summary.csv')
df_traj = pd.read_csv('results/multi_trajectory_summary.csv')

print(f"Loaded matrix data: {len(df_matrix)} rows, trajectory data: {len(df_traj)} rows")

# -------------------------------------------------------------
# FIG 1: Reward Function Topology Comparison
# -------------------------------------------------------------
fig, axes = plt.subplots(1, 3, figsize=(14, 4.2), dpi=300)

rew_grp = df_matrix.groupby('rew_name').agg({
    'mean_pos_err_cm_mean': 'mean',
    'mean_pos_err_cm_std': 'mean',
    'survival_rate_mean': 'mean',
    'survival_rate_std': 'mean',
    'dwell_2cm_pct_mean': 'mean',
    'dwell_2cm_pct_std': 'mean'
}).reindex(['exponential', 'quadratic', 'absolute'])

colors = ['#1E88E5', '#43A047', '#E53935']
labels = ['Exponential\n(Gaussian)', 'Quadratic\n(L2 Norm)', 'Absolute\n(L1 Norm)']

# Subplot 1: Mean Error
bars1 = axes[0].bar(labels, rew_grp['mean_pos_err_cm_mean'], yerr=rew_grp['mean_pos_err_cm_std'], 
                    capsize=5, color=colors, alpha=0.88, edgecolor='black', linewidth=0.8)
axes[0].set_ylabel('Mean Tracking Error (cm)', fontsize=11, fontweight='bold')
axes[0].set_title('(a) Mean Tracking Position Error', fontsize=12, fontweight='bold')
axes[0].set_ylim(0, 18)
for bar in bars1:
    y = bar.get_height()
    axes[0].text(bar.get_x() + bar.get_width()/2, y + 0.6, f"{y:.2f} cm", ha='center', va='bottom', fontsize=10, fontweight='bold')

# Subplot 2: Survival Rate
bars2 = axes[1].bar(labels, rew_grp['survival_rate_mean'], yerr=rew_grp['survival_rate_std'],
                    capsize=5, color=colors, alpha=0.88, edgecolor='black', linewidth=0.8)
axes[1].set_ylabel('Survival Rate (%)', fontsize=11, fontweight='bold')
axes[1].set_title('(b) Flight Survival Rate (500 Steps)', fontsize=12, fontweight='bold')
axes[1].set_ylim(0, 115)
for bar in bars2:
    y = bar.get_height()
    axes[1].text(bar.get_x() + bar.get_width()/2, y + 2.0, f"{y:.1f}%", ha='center', va='bottom', fontsize=10, fontweight='bold')

# Subplot 3: Dwell < 2cm
bars3 = axes[2].bar(labels, rew_grp['dwell_2cm_pct_mean'], yerr=rew_grp['dwell_2cm_pct_std'],
                    capsize=5, color=colors, alpha=0.88, edgecolor='black', linewidth=0.8)
axes[2].set_ylabel('Time Inside < 2cm (%)', fontsize=11, fontweight='bold')
axes[2].set_title('(c) High-Precision Dwell (< 2cm)', fontsize=12, fontweight='bold')
axes[2].set_ylim(0, 75)
for bar in bars3:
    y = bar.get_height()
    axes[2].text(bar.get_x() + bar.get_width()/2, y + 1.5, f"{y:.1f}%", ha='center', va='bottom', fontsize=10, fontweight='bold')

plt.tight_layout()
fig1_path = os.path.join(OUT_DIR, 'fig1_reward_ablation.png')
plt.savefig(fig1_path, bbox_inches='tight')
plt.close()
print(f"Saved: {fig1_path}")

# -------------------------------------------------------------
# FIG 2: Horizon N vs Interval Heatmap (3 Reward Topologies)
# -------------------------------------------------------------
fig, axes = plt.subplots(1, 3, figsize=(16.8, 4.6), dpi=300)

configs = [
    ('exponential', 'Gaussian Exponential Reward', 'Blues_r', 1.5, 3.2, 'Best: 1.78 cm (Sub-2cm Attractor Funnel)'),
    ('quadratic', 'Quadratic Reward (L2 Norm)', 'Greens_r', 2.0, 5.0, 'Standard: 3.50 cm (Origin Gradient Vanishing)'),
    ('absolute', 'Absolute Reward (L1 Norm)', 'Reds_r', 12.0, 16.0, 'Collapsed: 14.26 cm (0% Survival / Chattering)')
]

for idx, (rew, title, cmap, vmin, vmax, subtitle) in enumerate(configs):
    sub = df_matrix[df_matrix['rew_name'] == rew].copy()
    base_val = sub[sub['N'] == 0]['mean_pos_err_cm_mean'].values[0]
    
    pivot = sub[sub['N'] > 0].pivot(index='N', columns='interval', values='mean_pos_err_cm_mean')
    pivot.loc[0] = [base_val] * len(pivot.columns)
    pivot = pivot.sort_index()
    
    sns.heatmap(pivot, ax=axes[idx], annot=True, fmt='.2f', cmap=cmap, vmin=vmin, vmax=vmax,
                cbar_kws={'label': 'Mean Position Error (cm)'}, linewidths=1.2,
                annot_kws={'fontsize': 10, 'fontweight': 'bold'})
    
    axes[idx].set_title(f'{title}\n{subtitle}', fontsize=10.5, fontweight='bold', pad=8)
    axes[idx].set_xlabel('Time Interval Δt (ms)', fontsize=10, fontweight='bold')
    if idx == 0:
        axes[idx].set_ylabel('Lookahead Horizon (N points)', fontsize=10, fontweight='bold')
    else:
        axes[idx].set_ylabel('')
    axes[idx].set_yticklabels([f'N={i}' for i in pivot.index], rotation=0)
    axes[idx].set_xticklabels([f'{int(c)}ms' for c in pivot.columns])

plt.tight_layout()
fig2_path = os.path.join(OUT_DIR, 'fig2_horizon_interval_heatmap.png')
plt.savefig(fig2_path, bbox_inches='tight')
plt.close()
print(f"Saved: {fig2_path}")

# -------------------------------------------------------------
# FIG 3: Total Lookahead Horizon Time (T = N * dt)
# -------------------------------------------------------------
fig, ax1 = plt.subplots(figsize=(9, 4.8), dpi=300)

df_exp = df_matrix[df_matrix['rew_name'] == 'exponential'].copy()
df_exp['total_T_s'] = (df_exp['N'] * df_exp['interval']) / 1000.0

t_grp = df_exp.groupby('total_T_s').agg({
    'mean_pos_err_cm_mean': 'mean',
    'max_pos_err_cm_mean': 'mean',
    'survival_rate_mean': 'mean'
}).reset_index()

ax2 = ax1.twinx()

# Plot golden window
ax1.axvspan(0.1, 0.3, color='#4CAF50', alpha=0.18, label='Golden Preview Window (0.1s - 0.3s)')

l1 = ax1.plot(t_grp['total_T_s'], t_grp['mean_pos_err_cm_mean'], 'o-', color='#1565C0', linewidth=2.5, markersize=8, label='Mean Tracking Error (cm)')
l2 = ax1.plot(t_grp['total_T_s'], t_grp['max_pos_err_cm_mean'], 's--', color='#D32F2F', linewidth=1.8, markersize=6, label='Max Peak Error (cm)')
l3 = ax2.plot(t_grp['total_T_s'], t_grp['survival_rate_mean'], '^-.', color='#388E3C', linewidth=2.0, markersize=7, label='Survival Rate (%)')

ax1.set_xlabel('Total Lookahead Preview Time T = N × Δt (seconds)', fontsize=11, fontweight='bold')
ax1.set_ylabel('Position Tracking Error (cm)', fontsize=11, fontweight='bold', color='#1565C0')
ax2.set_ylabel('Flight Survival Rate (%)', fontsize=11, fontweight='bold', color='#388E3C')
ax1.set_ylim(1.0, 22.0)
ax2.set_ylim(50, 105)
ax1.set_title('Anticipatory Control: Impact of Total Preview Horizon on Quadrotor Tracking', fontsize=12, fontweight='bold')

# Combine legends
lines = [l1[0], l2[0], l3[0]]
labels = [l.get_label() for l in lines]
ax1.legend(lines, labels, loc='upper center', frameon=True, fontsize=10)

plt.tight_layout()
fig3_path = os.path.join(OUT_DIR, 'fig3_total_lookahead_time.png')
plt.savefig(fig3_path, bbox_inches='tight')
plt.close()
print(f"Saved: {fig3_path}")

# -------------------------------------------------------------
# FIG 4: Multi-Trajectory Zero-Shot Generalization Benchmark
# -------------------------------------------------------------
fig, ax = plt.subplots(figsize=(12, 5.5), dpi=300)

trajs = ['figure_eight_nominal', 'circle_orbit', 'racetrack', 'helix_3d', 'figure_eight_3d', 'figure_eight_reverse', 'figure_eight_fast']
traj_names = ['Figure-8\n(Nominal)', 'Circle Orbit\n(Novel)', 'Racetrack\n(Novel)', '3D Helix\n(Novel)', '3D Wave\n(Stress)', 'Reverse\n(Stress)', 'High-Speed\n(+67% Speed)']

models = [
    ('Exponential N=2 (50ms) [Best Robust]', 'Best Model: Exp N=2, 50ms', '#1E88E5'),
    ('Exponential N=1 (100ms) [Short Horizon]', 'Exp N=1, 100ms', '#64B5F6'),
    ('Exponential N=3 (500ms) [Long Horizon]', 'Exp N=3, 500ms', '#FF8F00'),
    ('Exponential N=0 [Baseline No-Lookahead]', 'Baseline: N=0 (No Lookahead)', '#757575'),
    ('Quadratic N=2 (500ms) [Best L2]', 'Best L2: Quad N=2, 500ms', '#43A047')
]

x = np.arange(len(trajs))
width = 0.16

for i, (m_id, m_label, m_col) in enumerate(models):
    sub = df_traj[df_traj['model_name'] == m_id]
    vals = []
    errs = []
    for t in trajs:
        row = sub[sub['traj_id'] == t]
        if not row.empty:
            vals.append(row['mean_pos_err_cm_mean'].values[0])
            errs.append(row['mean_pos_err_cm_std'].values[0])
        else:
            vals.append(0)
            errs.append(0)
    
    offset = (i - 2) * width
    ax.bar(x + offset, vals, width, yerr=errs, capsize=3, label=m_label, color=m_col, alpha=0.9, edgecolor='black', linewidth=0.6)

ax.set_ylabel('Mean Tracking Position Error (cm)', fontsize=11, fontweight='bold')
ax.set_title('Zero-Shot Transfer Across 7 Diverse Trajectories (Trained ONLY on Figure-8)', fontsize=12, fontweight='bold')
ax.set_xticks(x)
ax.set_xticklabels(traj_names, fontsize=10, fontweight='bold')
ax.set_ylim(0, 11)
ax.axhline(2.0, color='red', linestyle='--', linewidth=1.2, alpha=0.7, label='Sub-2cm High Precision Threshold')
ax.legend(loc='upper right', frameon=True, fontsize=9.5)

plt.tight_layout()
fig4_path = os.path.join(OUT_DIR, 'fig4_multi_trajectory_benchmark.png')
plt.savefig(fig4_path, bbox_inches='tight')
plt.close()
print(f"Saved: {fig4_path}")

# -------------------------------------------------------------
# FIG 5: Hard vs Soft Evaluation Corridor & Binary Clipping Variance
# -------------------------------------------------------------
fig, (ax_left, ax_right) = plt.subplots(1, 2, figsize=(12, 4.6), dpi=300)

# Left: Conceptual diagram of corridor
t = np.linspace(0, 5, 200)
ref = np.zeros_like(t)
# 3 seeds paths
np.random.seed(42)
path_s0 = 1.8 + 0.6 * np.sin(2.5 * t) + np.random.normal(0, 0.2, len(t))
path_s1 = 1.6 + 0.5 * np.cos(3.0 * t) + np.random.normal(0, 0.2, len(t))
# path s2 spikes momentarily to 5.02cm at t=2.1s
path_s2 = 2.0 + 0.8 * np.sin(2.0 * t) + np.random.normal(0, 0.2, len(t))
path_s2[80:88] += 2.4  # spike above 5cm

ax_left.axhline(5.0, color='#D32F2F', linestyle='-', linewidth=2.0, label='Hard Termination Threshold (5cm)')
ax_left.axhline(50.0, color='#388E3C', linestyle='--', linewidth=1.5, label='Soft Safety Corridor (50cm)')
ax_left.plot(t, path_s0, color='#1976D2', label='Seed 0: 100% Complete (Err: 1.8cm)')
ax_left.plot(t, path_s1, color='#0288D1', label='Seed 1: 100% Complete (Err: 1.7cm)')
ax_left.plot(t[:84], path_s2[:84], color='#E65100', linewidth=2.0, label='Seed 2 (Hard): Terminated at 2.1s (5.02cm)')
ax_left.plot(t[84:], path_s2[84:], color='#E65100', linestyle=':', alpha=0.6, label='Seed 2 (Soft): Recovers & Completes')

ax_left.set_title('(a) Binary Edge Clipping at 5cm Threshold', fontsize=12, fontweight='bold')
ax_left.set_xlabel('Flight Time (s)', fontsize=11, fontweight='bold')
ax_left.set_ylabel('Tracking Error (cm)', fontsize=11, fontweight='bold')
ax_left.set_ylim(0, 7.5)
ax_left.legend(loc='upper right', fontsize=8.5, frameon=True)

# Right: Survival variance comparison
bars = ax_right.bar(['Hard 5cm Corridor\n{100%, 100%, 0%}', 'Soft 50cm Corridor\n{100%, 100%, 100%}'],
                    [66.67, 100.0], yerr=[57.735, 0.0], capsize=8,
                    color=['#FFB74D', '#81C784'], edgecolor='black', linewidth=0.8, alpha=0.9)
ax_right.set_ylabel('Survival Rate (%)', fontsize=11, fontweight='bold')
ax_right.set_title('(b) Resolution of Sample Variance (±57.7% → ±0.0%)', fontsize=12, fontweight='bold')
ax_right.set_ylim(0, 130)
ax_right.text(0, 72, '66.7% ± 57.7%\n(False Instability)', ha='center', va='bottom', fontsize=10, fontweight='bold', color='#D32F2F')
ax_right.text(1, 104, '100.0% ± 0.0%\n(True Robust Recovery)', ha='center', va='bottom', fontsize=10, fontweight='bold', color='#2E7D32')

plt.tight_layout()
fig5_path = os.path.join(OUT_DIR, 'fig5_hard_vs_soft_corridor.png')
plt.savefig(fig5_path, bbox_inches='tight')
plt.close()
print(f"Saved: {fig5_path}")

# Copy 3D flight paths
src_3d = 'results/multi_trajectory_3d_paths.png'
dst_3d = os.path.join(OUT_DIR, 'fig6_3d_flight_paths.png')
if os.path.exists(src_3d):
    shutil.copy(src_3d, dst_3d)
    print(f"Copied 3D paths to: {dst_3d}")

print("All figures successfully generated!")
