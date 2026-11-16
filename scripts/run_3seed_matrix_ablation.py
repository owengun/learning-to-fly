import subprocess
import os
import glob
import re
import json
import time
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

MAX_STEPS = 1500000
DEFAULT_WORKERS = 1
SEEDS = [0, 1, 2]

REWARDS = [
    (0, "quadratic"),
    (1, "absolute"),
    (2, "exponential"),
]

INTERVALS = [50, 100, 200, 500]

def build_task_list(seeds=SEEDS):
    tasks = []
    for seed in seeds:
        for rew_id, rew_name in REWARDS:
            # N = 0 (interval N/A, use 0)
            tasks.append({
                'seed': seed,
                'N': 0,
                'interval': 0,
                'rew_id': rew_id,
                'rew_name': rew_name,
                'label': f"N=0_rew={rew_name}_s{seed}"
            })
            # N = 1, 2, 3
            for n in [1, 2, 3]:
                for interval in INTERVALS:
                    tasks.append({
                        'seed': seed,
                        'N': n,
                        'interval': interval,
                        'rew_id': rew_id,
                        'rew_name': rew_name,
                        'label': f"N={n}_i={interval}ms_rew={rew_name}_s{seed}"
                    })
    return tasks

def find_checkpoint(n, interval, rew_id, seed):
    if n == 0:
        tag = f"_t0_rew{rew_id}_"
    else:
        tag = f"_t{n}_i{interval}_rew{rew_id}_"
    seed_tag = f"_{seed:03d}"

    checkpoint_base = "checkpoints/multirotor_td3"
    matching_dirs = []
    for d in glob.glob(os.path.join(checkpoint_base, "*")):
        base = os.path.basename(d)
        if os.path.isdir(d) and tag in base and base.endswith(seed_tag):
            matching_dirs.append(d)

    if not matching_dirs:
        return None
    matching_dirs.sort()
    latest_dir = matching_dirs[-1]

    h5_files = glob.glob(os.path.join(latest_dir, "*.h5"))
    if not h5_files:
        return None
    h5_files.sort()
    return h5_files[-1]

def run_single_training(task):
    n = task['N']
    interval = task['interval']
    rew_id = task['rew_id']
    seed = task['seed']
    label = task['label']

    cp = find_checkpoint(n, interval, rew_id, seed)
    if cp and "1500000" in cp:
        print(f"[{time.strftime('%H:%M:%S')}] SKIP: {label} (Already trained: {cp})", flush=True)
        return {**task, 'elapsed_train_s': 0.0, 'status': 'ALREADY_EXISTS'}

    os.makedirs("logs/matrix_3seed_runs", exist_ok=True)
    log_file = f"logs/matrix_3seed_runs/train_{label}.log"

    print(f"[{time.strftime('%H:%M:%S')}] START: {label} (1.5M steps, seed={seed})", flush=True)
    t0 = time.time()
    cmd = ["./build/src/training_headless", str(n), str(interval), str(rew_id), str(seed), str(MAX_STEPS)]

    with open(log_file, "w") as f:
        res = subprocess.run(cmd, stdout=f, stderr=subprocess.STDOUT)

    elapsed = time.time() - t0
    status = "SUCCESS" if res.returncode == 0 else f"FAILED({res.returncode})"
    print(f"[{time.strftime('%H:%M:%S')}] {status}: {label} ({elapsed:.1f}s)", flush=True)
    return {**task, 'elapsed_train_s': elapsed, 'status': status}

def evaluate_task(task):
    n = task['N']
    interval = task['interval']
    rew_id = task['rew_id']
    seed = task['seed']
    label = task['label']

    cp = find_checkpoint(n, interval, rew_id, seed)
    if not cp:
        print(f"Warning: Checkpoint not found for {label}")
        return {**task, 'eval_success': False}

    cmd = ["./build/src/evaluate_models", cp, str(n), str(interval if interval > 0 else 100)]
    res = subprocess.run(cmd, capture_output=True, text=True)

    metrics = None
    for line in res.stdout.splitlines():
        if "METRICS_JSON:" in line:
            json_str = line.split("METRICS_JSON:")[1].strip()
            try:
                metrics = json.loads(json_str)
            except Exception as e:
                print(f"Error parsing JSON for {label}: {e}")
            break

    if metrics:
        return {
            **task,
            'checkpoint': cp,
            'eval_success': True,
            'mean_pos_err_cm': metrics['mean_err_m'] * 100.0,
            'rmse_pos_err_cm': metrics['rmse_err_m'] * 100.0,
            'max_pos_err_cm': metrics['max_err_m'] * 100.0,
            'survival_rate': metrics['survival'] * 100.0,
            'dwell_5cm_pct': metrics['dwell_5cm'] * 100.0,
            'dwell_2cm_pct': metrics['dwell_2cm'] * 100.0,
            'dwell_1cm_pct': metrics['dwell_1cm'] * 100.0,
            'avg_ep_length': metrics['ep_length']
        }
    else:
        print(f"Failed to get metrics for {label}")
        return {**task, 'checkpoint': cp, 'eval_success': False}

def aggregate_summary(raw_df):
    metric_cols = [
        'mean_pos_err_cm', 'rmse_pos_err_cm', 'max_pos_err_cm',
        'dwell_5cm_pct', 'dwell_2cm_pct', 'dwell_1cm_pct',
        'survival_rate', 'avg_ep_length'
    ]
    
    group_cols = ['rew_id', 'rew_name', 'N', 'interval']
    grouped = raw_df[raw_df['eval_success'] == True].groupby(group_cols)
    
    summary_rows = []
    for (rew_id, rew_name, n, interval), grp in grouped:
        row = {
            'rew_id': rew_id,
            'rew_name': rew_name,
            'N': n,
            'interval': interval,
            'seed_count': len(grp)
        }
        for col in metric_cols:
            vals = grp[col].values
            row[f"{col}_mean"] = np.mean(vals)
            row[f"{col}_std"] = np.std(vals, ddof=1) if len(vals) > 1 else 0.0
        summary_rows.append(row)
        
    summary_df = pd.DataFrame(summary_rows)
    return summary_df

def generate_visualizations(summary_df):
    os.makedirs("results", exist_ok=True)
    reward_names = ['quadratic', 'absolute', 'exponential']
    reward_titles = ['Quadratic Reward (L2)', 'Absolute Reward (L1)', 'Exponential Gaussian Reward']

    fig, axes = plt.subplots(2, 3, figsize=(20, 12))
    n_values = [0, 1, 2, 3]
    intervals = [50, 100, 200, 500]

    for col, (rew, title) in enumerate(zip(reward_names, reward_titles)):
        sub_df = summary_df[summary_df['rew_name'] == rew]

        err_mean_matrix = np.full((len(n_values), len(intervals)), np.nan)
        err_std_matrix = np.full((len(n_values), len(intervals)), np.nan)
        dwell_mean_matrix = np.full((len(n_values), len(intervals)), np.nan)
        dwell_std_matrix = np.full((len(n_values), len(intervals)), np.nan)

        for i, n in enumerate(n_values):
            if n == 0:
                row_0 = sub_df[sub_df['N'] == 0]
                if not row_0.empty:
                    err_mean_matrix[i, :] = row_0['mean_pos_err_cm_mean'].values[0]
                    err_std_matrix[i, :] = row_0['mean_pos_err_cm_std'].values[0]
                    dwell_mean_matrix[i, :] = row_0['dwell_2cm_pct_mean'].values[0]
                    dwell_std_matrix[i, :] = row_0['dwell_2cm_pct_std'].values[0]
            else:
                for j, interval in enumerate(intervals):
                    match = sub_df[(sub_df['N'] == n) & (sub_df['interval'] == interval)]
                    if not match.empty:
                        err_mean_matrix[i, j] = match['mean_pos_err_cm_mean'].values[0]
                        err_std_matrix[i, j] = match['mean_pos_err_cm_std'].values[0]
                        dwell_mean_matrix[i, j] = match['dwell_2cm_pct_mean'].values[0]
                        dwell_std_matrix[i, j] = match['dwell_2cm_pct_std'].values[0]

        # 1. Error Heatmap
        im_err = axes[0, col].imshow(err_mean_matrix, cmap='YlOrRd_r', vmin=1.0, vmax=3.5)
        axes[0, col].set_title(f"{title}\nMean Pos Error (Mean ± Std, cm)", fontsize=11, fontweight='bold')
        axes[0, col].set_xticks(range(len(intervals)))
        axes[0, col].set_xticklabels([f"{x}ms" for x in intervals], fontsize=10)
        axes[0, col].set_yticks(range(len(n_values)))
        axes[0, col].set_yticklabels([f"N={n}" for n in n_values], fontsize=10)
        axes[0, col].set_xlabel("Lookahead Interval (dt)", fontsize=10)
        axes[0, col].set_ylabel("Lookahead Horizon (N)", fontsize=10)
        fig.colorbar(im_err, ax=axes[0, col], fraction=0.046, pad=0.04, label="Error (cm)")

        for i in range(len(n_values)):
            for j in range(len(intervals)):
                val_m = err_mean_matrix[i, j]
                val_s = err_std_matrix[i, j]
                if not np.isnan(val_m):
                    txt = f"{val_m:.2f}\n±{val_s:.2f}"
                else:
                    txt = "N/A"
                axes[0, col].text(j, i, txt, ha='center', va='center', color='black', fontweight='bold', fontsize=8)

        # 2. Dwell Heatmap
        im_dwell = axes[1, col].imshow(dwell_mean_matrix, cmap='Blues', vmin=20, vmax=100)
        axes[1, col].set_title(f"{title}\n<2cm Dwell Rate (Mean ± Std, %)", fontsize=11, fontweight='bold')
        axes[1, col].set_xticks(range(len(intervals)))
        axes[1, col].set_xticklabels([f"{x}ms" for x in intervals], fontsize=10)
        axes[1, col].set_yticks(range(len(n_values)))
        axes[1, col].set_yticklabels([f"N={n}" for n in n_values], fontsize=10)
        axes[1, col].set_xlabel("Lookahead Interval (dt)", fontsize=10)
        axes[1, col].set_ylabel("Lookahead Horizon (N)", fontsize=10)
        fig.colorbar(im_dwell, ax=axes[1, col], fraction=0.046, pad=0.04, label="Rate (%)")

        for i in range(len(n_values)):
            for j in range(len(intervals)):
                val_m = dwell_mean_matrix[i, j]
                val_s = dwell_std_matrix[i, j]
                if not np.isnan(val_m):
                    txt = f"{val_m:.1f}%\n±{val_s:.1f}"
                else:
                    txt = "N/A"
                color = 'white' if val_m > 65 else 'black'
                axes[1, col].text(j, i, txt, ha='center', va='center', color=color, fontweight='bold', fontsize=8)

    plt.suptitle("3-Seed Full Factorial Trajectory Ablation: N x Interval x Reward Function (Mean ± Std)", fontsize=14, fontweight='bold', y=0.98)
    plt.tight_layout()
    output_path = "results/matrix_ablation_3seed_heatmaps.png"
    plt.savefig(output_path, dpi=200)
    print(f"Saved 3-seed heatmap to: {output_path}")

def generate_markdown_report(summary_df):
    report_lines = []
    report_lines.append("# 전수 요인 궤적 추종 3-Seed 소프트 복도(50cm) 종합 분석 보고서")
    report_lines.append("")
    report_lines.append("본 보고서는 평가 시 **엄격한 5cm 조기 탈락 제약을 50cm 소프트 안전 한계로 완화**하여, 순간적인 1~2mm 경계 초과로 인한 조기 중단(Survivorship Bias) 없이 **500스텝(5.0초) 전 구간에 대한 실질적인 위치 추종 오차, 복원력, 체류율(3-Seed Mean ± Sample Std)**을 공정하게 평가한 최종 결과입니다.")
    report_lines.append("")
    report_lines.append("---")
    report_lines.append("")
    report_lines.append("## 1. 보상 함수별 최고 성능 모델 요약 (3-Seed Mean ± Std)")
    report_lines.append("")
    report_lines.append("| 보상 함수 유형 | 최적 조합 ($N, \\Delta t$) | 평균 위치 오차 (cm) | RMS 위치 오차 (cm) | 최대 위치 오차 (cm) | $<5\\text{cm}$ 체류율 (%) | $<2\\text{cm}$ 체류율 (%) | 완주율 (%) |")
    report_lines.append("| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |")

    for rew in ['quadratic', 'absolute', 'exponential']:
        sub = summary_df[summary_df['rew_name'] == rew]
        if not sub.empty:
            best_row = sub.sort_values(by='mean_pos_err_cm_mean').iloc[0]
            cfg = f"$N={int(best_row['N'])}, {int(best_row['interval'])}ms$" if best_row['N'] > 0 else "Baseline ($N=0$)"
            err_str = f"**${best_row['mean_pos_err_cm_mean']:.2f} \\pm {best_row['mean_pos_err_cm_std']:.2f}$**"
            rmse_str = f"${best_row['rmse_pos_err_cm_mean']:.2f} \\pm {best_row['rmse_pos_err_cm_std']:.2f}$"
            max_str = f"${best_row['max_pos_err_cm_mean']:.2f} \\pm {best_row['max_pos_err_cm_std']:.2f}$"
            dwell5_str = f"${best_row['dwell_5cm_pct_mean']:.1f} \\pm {best_row['dwell_5cm_pct_std']:.1f}\\%$"
            dwell2_str = f"**${best_row['dwell_2cm_pct_mean']:.1f} \\pm {best_row['dwell_2cm_pct_std']:.1f}\\%$**"
            surv_str = f"${best_row['survival_rate_mean']:.1f} \\pm {best_row['survival_rate_std']:.1f}\\%$"
            report_lines.append(f"| **{rew.capitalize()}** | {cfg} | {err_str} | {rmse_str} | {max_str} | {dwell5_str} | {dwell2_str} | {surv_str} |")

    report_lines.append("")
    report_lines.append("---")
    report_lines.append("")
    report_lines.append("## 2. 전체 39개 조합 3-Seed 세부 결과 매트릭스")
    report_lines.append("")
    report_lines.append("| 보상 함수 | Horizon $N$ | Interval $\\Delta t$ | 평균 오차 (cm) | RMS 오차 (cm) | 최대 오차 (cm) | $<5\\text{cm}$ 체류율 | $<2\\text{cm}$ 체류율 | $<1\\text{cm}$ 체류율 | 완주율 |")
    report_lines.append("| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |")

    for _, r in summary_df.sort_values(by=['rew_id', 'N', 'interval']).iterrows():
        iv_str = f"{int(r['interval'])}ms" if r['N'] > 0 else "-"
        err_str = f"{r['mean_pos_err_cm_mean']:.2f} ± {r['mean_pos_err_cm_std']:.2f}"
        rmse_str = f"{r['rmse_pos_err_cm_mean']:.2f} ± {r['rmse_pos_err_cm_std']:.2f}"
        max_str = f"{r['max_pos_err_cm_mean']:.2f} ± {r['max_pos_err_cm_std']:.2f}"
        d5_str = f"{r['dwell_5cm_pct_mean']:.1f} ± {r['dwell_5cm_pct_std']:.1f}%"
        d2_str = f"{r['dwell_2cm_pct_mean']:.1f} ± {r['dwell_2cm_pct_std']:.1f}%"
        d1_str = f"{r['dwell_1cm_pct_mean']:.1f} ± {r['dwell_1cm_pct_std']:.1f}%"
        surv_str = f"{r['survival_rate_mean']:.1f} ± {r['survival_rate_std']:.1f}%"
        report_lines.append(f"| {r['rew_name']} | N={int(r['N'])} | {iv_str} | {err_str} | {rmse_str} | {max_str} | {d5_str} | {d2_str} | {d1_str} | {surv_str} |")

    report_lines.append("")
    report_path = "results/matrix_ablation_3seed_evaluation.md"
    with open(report_path, "w") as f:
        f.write("\n".join(report_lines) + "\n")
    print(f"Saved 3-seed report to: {report_path}")

    report_lines.append("")
    report_path = "results/matrix_ablation_3seed_evaluation.md"
    with open(report_path, "w") as f:
        f.write("\n".join(report_lines) + "\n")
    print(f"Saved 3-seed report to: {report_path}")

def main():
    parser = argparse.ArgumentParser(description="Run 3-Seed Full Factorial Matrix Ablation")
    parser.add_argument("--workers", type=int, default=DEFAULT_WORKERS, help="Number of parallel workers")
    parser.add_argument("--seeds", nargs="+", type=int, default=SEEDS, help="Random seeds to evaluate/train")
    parser.add_argument("--eval-only", action="store_true", help="Skip training and only evaluate available checkpoints")
    args = parser.parse_args()

    tasks = build_task_list(args.seeds)
    print(f"Total tasks: {len(tasks)} across seeds {args.seeds} (Workers: {args.workers})")

    if not args.eval_only:
        print("Starting 3-seed parallel training...")
        with ProcessPoolExecutor(max_workers=args.workers) as executor:
            futures = {executor.submit(run_single_training, task): task for task in tasks}
            for fut in as_completed(futures):
                try:
                    res = fut.result()
                except Exception as e:
                    task = futures[fut]
                    print(f"Task failed with exception: {task['label']}: {e}")

    print("\nStarting evaluation of all checkpoints across 3 seeds...")
    eval_results = []
    for task in tasks:
        ev = evaluate_task(task)
        eval_results.append(ev)

    raw_df = pd.DataFrame(eval_results)
    raw_csv_path = "results/matrix_ablation_3seed_raw.csv"
    raw_df.to_csv(raw_csv_path, index=False)
    print(f"Saved raw 3-seed evaluation to: {raw_csv_path}")

    summary_df = aggregate_summary(raw_df)
    summary_csv_path = "results/matrix_ablation_3seed_summary.csv"
    summary_df.to_csv(summary_csv_path, index=False)
    print(f"Saved aggregated summary to: {summary_csv_path}")

    generate_visualizations(summary_df)
    generate_markdown_report(summary_df)
    print("3-Seed ablation and evaluation workflow finished successfully!")

if __name__ == "__main__":
    main()
