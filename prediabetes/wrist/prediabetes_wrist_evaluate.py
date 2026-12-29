# -*- coding: utf-8 -*-
"""
Created on Thu Mar 27 13:55:44 2025
Hysteresis-based Eating Episode Detector
Using P(E_w) predictions to generate episodes and Metrices evaluation

@author: kashi
"""

import pandas as pd
import numpy as np
from datetime import timedelta

# === Load model predictions and ground truth ===
pred_df = pd.read_csv("nanlocal_probabilities.csv")
pred_df.sort_values(by=["Participant", "Date", "Start Time"], inplace=True)
gt_df = pd.read_csv("predcombined_events.csv")
gt_df["GT_Start"] = pd.to_datetime(gt_df["event_date"] + " " + gt_df["start_time"])
gt_df["GT_End"] = pd.to_datetime(gt_df["event_date"] + " " + gt_df["end_time"])
gt_df.set_index(["participant_id", "event_date"], inplace=True)

# === Define Functions ===
def detect_episodes(df, TS, TE):
    episodes = []
    for (pid, date), group in df.groupby(["Participant", "Date"]):
        pe = group["P(E_w)"].values
        times = pd.to_datetime(group["Start Time"]).values
        T, t = len(pe), 0
        while t < T:
            while t < T and pe[t] < TS: t += 1
            if t >= T: break
            start = times[t]
            while t < T and pe[t] >= TE: t += 1
            end = times[t - 1] + pd.Timedelta(seconds=360)
            episodes.append({"Participant": pid, "Date": date, "Start": start, "End": end})
    return episodes

def merge_and_filter(episodes, min_dur=60, max_dur=2700, merge_gap=60):
    merged = []
    for ep in episodes:
        if not merged: merged.append(ep)
        else:
            last = merged[-1]
            if ep["Participant"] == last["Participant"] and ep["Date"] == last["Date"] and \
               (ep["Start"] - last["End"]).total_seconds() <= merge_gap:
                last["End"] = ep["End"]
            else:
                merged.append(ep)
    return [ep for ep in merged if min_dur <= (ep["End"] - ep["Start"]).total_seconds() <= max_dur]

def evaluate(pred_eps, gt_df):
    TP, FP = 0, 0
    matched_gt = set()
    start_errs, end_errs = [], []
    for ep in pred_eps:
        pid, date = ep["Participant"], ep["Date"]
        try:
            gt_day = gt_df.loc[(pid, date)]
        except KeyError:
            FP += 1
            continue
        if isinstance(gt_day, pd.Series):
            gt_day = gt_day.to_frame().T
        matched = False
        for i, gt in gt_day.iterrows():
            latest = max(ep["Start"], gt["GT_Start"])
            earliest = min(ep["End"], gt["GT_End"])
            if (earliest - latest).total_seconds() >= 1:
                matched = True
                if i not in matched_gt:
                    matched_gt.add(i)
                    start_errs.append((ep["Start"] - gt["GT_Start"]).total_seconds() / 60)
                    end_errs.append((ep["End"] - gt["GT_End"]).total_seconds() / 60)
                break
        if matched:
            TP += 1
        else:
            FP += 1
    FN = len(gt_df.index.difference(matched_gt))
    precision = TP / (TP + FP) if (TP + FP) > 0 else 0
    recall = TP / (TP + FN) if (TP + FN) > 0 else 0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0
    return {
        "TP": TP, "FP": FP, "FN": FN,
        "Precision": precision,
        "Recall (TPR)": recall,
        "F1 Score": f1,
        "FP/TP": FP / TP if TP > 0 else 0,
        "Start Error (min)": f"{np.mean(start_errs):.2f} ± {np.std(start_errs):.2f}" if start_errs else "N/A",
        "End Error (min)": f"{np.mean(end_errs):.2f} ± {np.std(end_errs):.2f}" if end_errs else "N/A",
    }

# === Grid Search ===
TS_vals = [0.9, 0.85, 0.8, 0.75, 0.70, 0.65, 0.60]
TE_vals = [0.5, 0.4, 0.3]
results = []

for TS in TS_vals:
    for TE in TE_vals:
        print(f"\n Testing TS={TS}, TE={TE}")
        raw_eps = detect_episodes(pred_df, TS, TE)
        final_eps = merge_and_filter(raw_eps)
        metrics = evaluate(final_eps, gt_df)
        print(metrics)
        results.append({"TS": TS, "TE": TE, **metrics})

# Save results
pd.DataFrame(results).to_csv("threshold_sweep_results.csv", index=False)
print("\n Sweep finished. Results saved to threshold_sweep_results.csv")


import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np

# Convert results to DataFrame
results_df = pd.DataFrame(results)

# Extract numerical values
results_df[["Start_Mean", "Start_Std"]] = results_df["Start Error (min)"].str.extract(r'([-+]?\d*\.?\d+) ± (\d*\.?\d+)').astype(float)
results_df[["End_Mean", "End_Std"]] = results_df["End Error (min)"].str.extract(r'([-+]?\d*\.?\d+) ± (\d*\.?\d+)').astype(float)

# Create pivot tables
pivot_tpr = results_df.pivot(index="TS", columns="TE", values="Recall (TPR)")
pivot_fp_tp = results_df.pivot(index="TS", columns="TE", values="FP/TP")

# For Start/End Error: heatmap color = mean, annotation = mean ± std
start_annot = results_df.pivot(index="TS", columns="TE", values="Start Error (min)")
start_data = results_df.pivot(index="TS", columns="TE", values="Start_Mean")

end_annot = results_df.pivot(index="TS", columns="TE", values="End Error (min)")
end_data = results_df.pivot(index="TS", columns="TE", values="End_Mean")

# Plot 2x2 grid
plt.figure(figsize=(16, 12))

# TPR
plt.subplot(2, 2, 1)
sns.heatmap(pivot_tpr, annot=True, cmap="YlGn", fmt=".2f")
plt.title("Recall (TPR)")
plt.xlabel("TE (End Threshold)")
plt.ylabel("TS (Start Threshold)")

# FP/TP
plt.subplot(2, 2, 2)
sns.heatmap(pivot_fp_tp, annot=True, fmt=".2f", cmap="rocket_r")
plt.title("FP/TP Ratio")
plt.xlabel("TE (End Threshold)")
plt.ylabel("TS (Start Threshold)")

# Start Error (with ± std)
plt.subplot(2, 2, 3)
sns.heatmap(start_data, annot=start_annot, fmt="", cmap="coolwarm")
plt.title("Start Error Mean ± Std (min)")
plt.xlabel("TE (End Threshold)")
plt.ylabel("TS (Start Threshold)")

# End Error (with ± std)
plt.subplot(2, 2, 4)
sns.heatmap(end_data, annot=end_annot, fmt="", cmap="coolwarm")
plt.title("End Error Mean ± Std (min)")
plt.xlabel("TE (End Threshold)")
plt.ylabel("TS (Start Threshold)")

plt.tight_layout()
plt.show()