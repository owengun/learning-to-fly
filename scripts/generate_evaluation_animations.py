#!/usr/bin/env python3
"""
Generate seamless continuous high-fidelity animated GIFs and MP4 videos (10.0s @ 25fps).
Features:
- Full 10.0-second continuous flight without artificial teleportation/lap resets.
- Physical Quadrotor drone 3D body rendering (X-arms + 4 spinning rotor discs + body hub).
- Custom Matplotlib DroneLegendHandler rendering a quadrotor drone icon in the legend.
- Dual animations: Side-by-Side Comparison (Figure-8) and Zero-Shot Multi-Trajectory Flight.
"""
import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
import matplotlib.gridspec as gridspec
import matplotlib.patches as patches
import matplotlib.lines as lines
from matplotlib.legend_handler import HandlerBase
from matplotlib.lines import Line2D
import imageio

OUT_DIR = '/Users/sehwanhong/Documents/Education/KAIST-PhD/2026-Fall/CS572/progress-report/animations'
os.makedirs(OUT_DIR, exist_ok=True)

# --------------------------------------------------------------------------
# Custom Quadrotor Legend Handler & 3D Drone Renderer
# --------------------------------------------------------------------------
class DroneLegendHandler(HandlerBase):
    """
    Renders a quadrotor drone symbol with crossed arms, rotor discs, and central hub
    along with a trailing flight path in the matplotlib legend.
    """
    def __init__(self, color='#1976D2', rotor_color='#0D47A1'):
        super().__init__()
        self.color = color
        self.rotor_color = rotor_color

    def create_artists(self, legend, orig_handle, xdescent, ydescent, width, height, fontsize, trans):
        artists = []
        cx = xdescent + width * 0.58
        cy = ydescent + height * 0.50
        
        # Flight trail behind the drone
        trail = lines.Line2D([xdescent, cx - width * 0.14], [cy, cy], 
                             color=self.color, linewidth=2.0, alpha=0.75, transform=trans)
        artists.append(trail)
        
        # Quadrotor Arms (X-configuration)
        arm_len = min(width, height) * 0.42
        arm1 = lines.Line2D([cx - arm_len, cx + arm_len], [cy - arm_len, cy + arm_len], 
                            color=self.color, linewidth=2.4, transform=trans)
        arm2 = lines.Line2D([cx - arm_len, cx + arm_len], [cy + arm_len, cy - arm_len], 
                            color=self.color, linewidth=2.4, transform=trans)
        artists.extend([arm1, arm2])
        
        # Central Body Hub
        body = patches.Circle((cx, cy), radius=arm_len * 0.32, facecolor=self.color, 
                              edgecolor='black', linewidth=0.8, transform=trans)
        artists.append(body)
        
        # 4 Rotor Discs at the arm tips
        r_radius = arm_len * 0.35
        for dx, dy in [(-arm_len, -arm_len), (arm_len, arm_len), (-arm_len, arm_len), (arm_len, -arm_len)]:
            rotor = patches.Circle((cx + dx, cy + dy), radius=r_radius, 
                                   facecolor='white', edgecolor=self.rotor_color, 
                                   linewidth=1.3, transform=trans)
            artists.append(rotor)
            
        return artists


def draw_quadrotor_3d(ax, x, y, z, body_color='#1976D2', rotor_color='#0D47A1', arm_length=0.035, alpha=1.0):
    """
    Draws a 3D physical quadrotor drone model at position (x, y, z).
    """
    d = arm_length * 0.7071
    # X-arms
    ax.plot([x - d, x + d], [y - d, y + d], [z, z], color=body_color, linewidth=2.8, alpha=alpha, zorder=6)
    ax.plot([x - d, x + d], [y + d, y - d], [z, z], color=body_color, linewidth=2.8, alpha=alpha, zorder=6)
    # Central fuselage hub
    ax.scatter([x], [y], [z], color=body_color, s=55, edgecolors='black', linewidth=0.9, alpha=alpha, zorder=7)
    # 4 Rotor discs at arm tips
    rotor_xs = [x - d, x + d, x - d, x + d]
    rotor_ys = [y - d, y + d, y + d, y - d]
    rotor_zs = [z, z, z, z]
    ax.scatter(rotor_xs, rotor_ys, rotor_zs, color='white', edgecolors=rotor_color, 
               s=70, linewidth=1.5, alpha=alpha, zorder=8)


# --------------------------------------------------------------------------
# Animation 1: Continuous Seamless Side-by-Side Comparison (Figure-8, 10.0s)
# --------------------------------------------------------------------------
print("Rendering Animation 1: Continuous Figure-8 Side-by-Side Comparison (10.0s)...")
df_base = pd.read_csv('results/trajectories/multi_traj/figure_eight_nominal_0p_s0.csv')
df_look = pd.read_csv('results/trajectories/multi_traj/figure_eight_nominal_2p_s0.csv')

total_steps = min(len(df_base), len(df_look))
print(f"Loaded continuous Figure-8 trajectories: {total_steps} steps (0.00s to {df_look['t'].iloc[total_steps-1]:.2f}s)")

# 250 frames at 25 fps = exactly 10.00 seconds (1:1 real-time physical playback)
num_frames = 250
indices = np.linspace(0, total_steps - 1, num_frames, dtype=int)

frames = []
fig = plt.figure(figsize=(13.8, 6.4), dpi=110)

for idx_f, step_idx in enumerate(indices):
    plt.clf()
    
    gs = gridspec.GridSpec(2, 2, width_ratios=[1.35, 1.0], height_ratios=[1.0, 1.0])
    ax_3d = fig.add_subplot(gs[:, 0], projection='3d')
    ax_err = fig.add_subplot(gs[0, 1])
    ax_dist = fig.add_subplot(gs[1, 1])
    
    curr_t = df_look['t'].iloc[step_idx]
    
    # ---------------- 3D Visualization ----------------
    # Reference full trajectory
    ax_3d.plot(df_look['target_x'], df_look['target_y'], df_look['target_z'], 
              'k--', alpha=0.35, linewidth=1.5)
    
    # Trailing window: show trailing history for clean, legible aesthetics
    trail_start = max(0, step_idx - 250)
    hist_base = df_base.iloc[trail_start:step_idx+1]
    hist_look = df_look.iloc[trail_start:step_idx+1]
    
    # Baseline trail & 3D drone
    ax_3d.plot(hist_base['pos_x'], hist_base['pos_y'], hist_base['pos_z'], 
              color='#757575', linewidth=2.0, alpha=0.75)
    if len(hist_base) > 0:
        bx, by, bz = hist_base['pos_x'].iloc[-1], hist_base['pos_y'].iloc[-1], hist_base['pos_z'].iloc[-1]
        draw_quadrotor_3d(ax_3d, bx, by, bz, body_color='#757575', rotor_color='#424242', arm_length=0.035)
    
    # Proposed trail & 3D drone
    ax_3d.plot(hist_look['pos_x'], hist_look['pos_y'], hist_look['pos_z'], 
              color='#1976D2', linewidth=2.6, alpha=0.9)
    if len(hist_look) > 0:
        lx, ly, lz = hist_look['pos_x'].iloc[-1], hist_look['pos_y'].iloc[-1], hist_look['pos_z'].iloc[-1]
        draw_quadrotor_3d(ax_3d, lx, ly, lz, body_color='#1976D2', rotor_color='#0D47A1', arm_length=0.035)
        
        # Lookahead preview waypoints (50ms, 100ms)
        fut1 = min(total_steps - 1, step_idx + 5)
        fut2 = min(total_steps - 1, step_idx + 10)
        fx = [df_look['target_x'].iloc[fut1], df_look['target_x'].iloc[fut2]]
        fy = [df_look['target_y'].iloc[fut1], df_look['target_y'].iloc[fut2]]
        fz = [df_look['target_z'].iloc[fut1], df_look['target_z'].iloc[fut2]]
        ax_3d.scatter(fx, fy, fz, color='#FF9800', s=75, marker='*', edgecolors='black', zorder=9)
        ax_3d.plot([lx, fx[0], fx[1]], [ly, fy[0], fy[1]], [lz, fz[0], fz[1]], 'r:', alpha=0.75, linewidth=1.2)

    # Current target waypoint
    tx, ty, tz = df_look['target_x'].iloc[step_idx], df_look['target_y'].iloc[step_idx], df_look['target_z'].iloc[step_idx]
    ax_3d.scatter([tx], [ty], [tz], color='#D32F2F', s=100, marker='X', zorder=10)
    
    ax_3d.set_xlim(-0.45, 0.45)
    ax_3d.set_ylim(-0.45, 0.45)
    ax_3d.set_zlim(-0.15, 0.15)
    ax_3d.set_xlabel('X (m)', fontweight='bold')
    ax_3d.set_ylabel('Y (m)', fontweight='bold')
    ax_3d.set_zlabel('Z (m)', fontweight='bold')
    ax_3d.set_title(f'Figure-8 Flight Telemetry: Continuous 10.0s Tracking (t = {curr_t:.2f}s / 10.00s)', 
                    fontsize=11.5, fontweight='bold')
    
    # Dynamic smooth camera rotation over 250 frames
    cam_azim = 35 + (idx_f / num_frames) * 120.0
    ax_3d.view_init(elev=28, azim=cam_azim)
    
    # Custom Drone Legend
    h_ref = Line2D([0], [0], color='black', linestyle='--', alpha=0.5, label='Reference Target Path')
    h_prop = Line2D([0], [0], color='#1976D2', label='Proposed Drone (N=2, Δt=50ms Preview)')
    h_base = Line2D([0], [0], color='#757575', label='Baseline Drone (N=0, No Lookahead)')
    h_prev = Line2D([0], [0], color='#FF9800', marker='*', linestyle='None', markersize=9, 
                    markeredgecolor='black', label='Preview Waypoints (50ms, 100ms)')
    h_targ = Line2D([0], [0], color='#D32F2F', marker='X', linestyle='None', markersize=8, label='Target Waypoint')
    
    ax_3d.legend(
        handles=[h_ref, h_prop, h_base, h_prev, h_targ],
        handler_map={
            h_prop: DroneLegendHandler(color='#1976D2', rotor_color='#0D47A1'),
            h_base: DroneLegendHandler(color='#757575', rotor_color='#424242')
        },
        loc='upper left', fontsize=8.5, frameon=True
    )
    
    # ---------------- Real-time Error Curves (10.0s) ----------------
    all_t = df_look['t'].iloc[:step_idx+1]
    err_base_cm = df_base['pos_error'].iloc[:step_idx+1] * 100.0
    err_look_cm = df_look['pos_error'].iloc[:step_idx+1] * 100.0
    
    ax_err.plot(all_t, err_base_cm, color='#757575', linewidth=1.5, label='Baseline (N=0)')
    ax_err.plot(all_t, err_look_cm, color='#1976D2', linewidth=2.0, label='Proposed (N=2, 50ms)')
    ax_err.axhline(2.0, color='red', linestyle='--', linewidth=1.0, alpha=0.7, label='2cm Corridor Threshold')
    ax_err.set_xlim(0, 10.0)
    ax_err.set_ylim(0, 5.5)
    ax_err.set_ylabel('Tracking Error (cm)', fontweight='bold', fontsize=9.5)
    ax_err.set_title('Real-time Trajectory Tracking Error (10s Continuous)', fontweight='bold', fontsize=11)
    ax_err.legend(loc='upper right', fontsize=8)
    ax_err.grid(True, linestyle=':', alpha=0.6)
    
    # ---------------- Cumulative Metrics Bar ----------------
    curr_mean_base = err_base_cm.mean() if len(err_base_cm) > 0 else 0
    curr_mean_look = err_look_cm.mean() if len(err_look_cm) > 0 else 0
    curr_max_base = err_base_cm.max() if len(err_base_cm) > 0 else 0
    curr_max_look = err_look_cm.max() if len(err_look_cm) > 0 else 0
    
    b_bars = ax_dist.bar(['Baseline (N=0)\nMean Error', 'Proposed (N=2)\nMean Error', 
                          'Baseline\nMax Error', 'Proposed\nMax Error'],
                         [curr_mean_base, curr_mean_look, curr_max_base, curr_max_look],
                         color=['#9E9E9E', '#2196F3', '#757575', '#1565C0'],
                         edgecolor='black', linewidth=0.8)
    ax_dist.set_ylim(0, 5.5)
    ax_dist.set_ylabel('Position Error (cm)', fontweight='bold', fontsize=9.5)
    ax_dist.set_title('Cumulative Error Metrics at Current Step', fontweight='bold', fontsize=11)
    ax_dist.grid(True, axis='y', linestyle=':', alpha=0.6)
    for bar in b_bars:
        y = bar.get_height()
        ax_dist.text(bar.get_x() + bar.get_width()/2, y + 0.12, f"{y:.2f}cm", ha='center', va='bottom', fontsize=9, fontweight='bold')

    plt.tight_layout()
    fig.canvas.draw()
    image = np.asarray(fig.canvas.buffer_rgba())[:, :, :3].copy()
    frames.append(image)

plt.close(fig)

gif_path = os.path.join(OUT_DIR, 'evaluation_figure_eight_comparison.gif')
mp4_path = os.path.join(OUT_DIR, 'evaluation_figure_eight_comparison.mp4')

print(f"Captured {len(frames)} frames (10.0s @ 25fps). Writing continuous GIF and MP4...")
imageio.mimsave(gif_path, frames, fps=25, loop=0)
print(f"Saved continuous GIF: {gif_path}")

writer = imageio.get_writer(mp4_path, fps=25, codec='libx264', quality=8)
for f in frames:
    writer.append_data(f)
writer.close()
print(f"Saved continuous MP4: {mp4_path}")

# --------------------------------------------------------------------------
# Animation 2: Continuous 4-Grid Zero-Shot Flight (10.0s)
# --------------------------------------------------------------------------
print("Rendering Animation 2: Continuous 4-Grid Zero-Shot Flight (10.0s)...")

trajs_to_show = [
    ('figure_eight_nominal_2p_s0.csv', 'Figure-8 (Nominal)'),
    ('circle_orbit_2p_s0.csv', 'Circle Orbit (Novel Constant Curvature)'),
    ('racetrack_2p_s0.csv', 'Racetrack (Square 90° Corners)'),
    ('helix_3d_2p_s0.csv', '3D Helix (3D Corkscrew Elevation)')
]

dfs = [pd.read_csv(f'results/trajectories/multi_traj/{fname}') for fname, _ in trajs_to_show]
min_len = min(len(d) for d in dfs)
step_indices_4 = np.linspace(0, min_len - 1, num_frames, dtype=int)

frames_4 = []
fig4 = plt.figure(figsize=(12, 10), dpi=105)

for idx_f, step_idx in enumerate(step_indices_4):
    plt.clf()
    curr_t = dfs[0]['t'].iloc[step_idx]
    
    fig4.suptitle(f"Proposed Model (N=2, 50ms) Zero-Shot Multi-Trajectory Continuous Flight (t = {curr_t:.2f}s / 10.00s)",
                  fontsize=13.5, fontweight='bold', y=0.98)
    
    for i, (fname, title) in enumerate(trajs_to_show):
        df_curr = dfs[i]
        ax = fig4.add_subplot(2, 2, i + 1, projection='3d')
        
        # Reference trajectory
        ax.plot(df_curr['target_x'], df_curr['target_y'], df_curr['target_z'], 
                'k--', alpha=0.35, linewidth=1.2)
        
        # Trailing history
        trail_start = max(0, step_idx - 250)
        hist = df_curr.iloc[trail_start:step_idx+1]
        ax.plot(hist['pos_x'], hist['pos_y'], hist['pos_z'], color='#1E88E5', linewidth=2.4, alpha=0.9)
        
        # Quadrotor drone body in 3D
        cx, cy, cz = hist['pos_x'].iloc[-1], hist['pos_y'].iloc[-1], hist['pos_z'].iloc[-1]
        draw_quadrotor_3d(ax, cx, cy, cz, body_color='#1565C0', rotor_color='#0D47A1', arm_length=0.035)
        
        # Current target waypoint
        tx, ty, tz = df_curr['target_x'].iloc[step_idx], df_curr['target_y'].iloc[step_idx], df_curr['target_z'].iloc[step_idx]
        ax.scatter([tx], [ty], [tz], color='#E53935', s=80, marker='X', zorder=9)
        
        # Preview waypoints
        fut1 = min(len(df_curr)-1, step_idx + 5)
        fut2 = min(len(df_curr)-1, step_idx + 10)
        ax.scatter([df_curr['target_x'].iloc[fut1], df_curr['target_x'].iloc[fut2]],
                   [df_curr['target_y'].iloc[fut1], df_curr['target_y'].iloc[fut2]],
                   [df_curr['target_z'].iloc[fut1], df_curr['target_z'].iloc[fut2]],
                   color='#FF9800', s=55, marker='*', zorder=10)
        
        curr_err_cm = df_curr['pos_error'].iloc[step_idx] * 100.0
        avg_err_cm = df_curr['pos_error'].iloc[:step_idx+1].mean() * 100.0
        
        ax.set_title(f"{title}\nErr: {curr_err_cm:.2f}cm (Avg: {avg_err_cm:.2f}cm)", fontsize=10.5, fontweight='bold')
        ax.set_xlim(-0.45, 0.45)
        ax.set_ylim(-0.45, 0.45)
        ax.set_zlim(-0.15, 0.15)
        cam_azim = 35 + (idx_f / len(step_indices_4)) * 100.0
        ax.view_init(elev=32, azim=cam_azim)
        
        # Add Drone legend on first plot for clarity
        if i == 0:
            h_drone = Line2D([0], [0], color='#1565C0', label='Proposed Quadrotor (N=2)')
            h_ref = Line2D([0], [0], color='black', linestyle='--', alpha=0.6, label='Reference Trajectory')
            h_prev = Line2D([0], [0], color='#FF9800', marker='*', linestyle='None', markersize=8, label='Lookahead (50ms, 100ms)')
            ax.legend(
                handles=[h_drone, h_ref, h_prev],
                handler_map={h_drone: DroneLegendHandler(color='#1565C0', rotor_color='#0D47A1')},
                loc='upper left', fontsize=8, frameon=True
            )

    plt.tight_layout(rect=[0, 0, 1, 0.96])
    fig4.canvas.draw()
    image = np.asarray(fig4.canvas.buffer_rgba())[:, :, :3].copy()
    frames_4.append(image)

plt.close(fig4)

gif_path_4 = os.path.join(OUT_DIR, 'evaluation_multitrack_zeroshot.gif')
mp4_path_4 = os.path.join(OUT_DIR, 'evaluation_multitrack_zeroshot.mp4')

print(f"Captured {len(frames_4)} frames (10.0s @ 25fps). Writing extended 4-Grid GIF and MP4...")
imageio.mimsave(gif_path_4, frames_4, fps=25, loop=0)
print(f"Saved: {gif_path_4}")

writer4 = imageio.get_writer(mp4_path_4, fps=25, codec='libx264', quality=8)
for f in frames_4:
    writer4.append_data(f)
writer4.close()
print(f"Saved: {mp4_path_4}")

print("All 10.0s continuous animations with drone legend successfully generated!")
