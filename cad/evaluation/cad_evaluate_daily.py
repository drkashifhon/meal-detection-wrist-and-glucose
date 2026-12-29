# -*- coding: utf-8 -*-
"""
Updated Tang et al. (2024) Evaluation Script

- Removes non-paper merge/filter logic

Batch Evaluation Script (Dynamic for Multiple PEd Files)
- Reads multiple prediction CSVs
- Evaluates time and episode metrics
- Single-threshold detection at 0.25
- Generates a heatmap summary across models
@author: kashi
"""

import pandas as pd
import numpy as np
from datetime import timedelta
import matplotlib.pyplot as plt
import seaborn as sns
import glob
import os

# === Load ground truth ===
gt_df = pd.read_csv("combined_events.csv")
gt_df["GT_Start"] = pd.to_datetime(gt_df["Date"] + " " + gt_df["Start_Time"])
gt_df["GT_End"] = pd.to_datetime(gt_df["Date"] + " " + gt_df["End_Time"])
gt_df.set_index(["Participant", "Date"], inplace=True)

# === Functions ===
def detect_episodes(df, threshold):
    episodes = []
    for (pid, date), group in df.groupby(["Participant", "Date"]):
        pe = group["PEd"].values
        times = pd.to_datetime(group["Timestamp"]).values
        T, t = len(pe), 0
        while t < T:
            while t < T and pe[t] < threshold:
                t += 1
            if t >= T:
                break
            start = times[t]
            while t < T and pe[t] >= threshold:
                t += 1
            end = times[t - 1] + pd.Timedelta(seconds=360)
            episodes.append({"Participant": pid, "Date": date, "Start": start, "End": end})
    return episodes

def evaluate_time_metrics(pred_df, gt_df, threshold):
    y_true, y_pred = [], []
    for (pid, date), group in pred_df.groupby(["Participant", "Date"]):
        try:
            gt_day = gt_df.loc[(pid, date)]
        except KeyError:
            gt_intervals = []
        else:
            if isinstance(gt_day, pd.Series):
                gt_day = gt_day.to_frame().T
            gt_intervals = [(row.GT_Start, row.GT_End) for _, row in gt_day.iterrows()]

        for _, row in group.iterrows():
            t = pd.to_datetime(row["Timestamp"])
            label = 0
            for (start, end) in gt_intervals:
                if start <= t <= end:
                    label = 1
                    break
            y_true.append(label)
            y_pred.append(1 if row["PEd"] >= threshold else 0)

    y_true = np.array(y_true)
    y_pred = np.array(y_pred)

    TP = np.sum((y_true == 1) & (y_pred == 1))
    TN = np.sum((y_true == 0) & (y_pred == 0))
    FP = np.sum((y_true == 0) & (y_pred == 1))
    FN = np.sum((y_true == 1) & (y_pred == 0))

    precision = TP / (TP + FP) if (TP + FP) > 0 else 0
    recall = TP / (TP + FN) if (TP + FN) > 0 else 0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0
    tnr = TN / (TN + FP) if (TN + FP) > 0 else 0
    accw = (recall + tnr) / 2

    return {
        "Precision": precision,
        "Recall (TPR)": recall,
        "TNR": tnr,
        "F1 Score": f1,
        "AccW": accw
    }

def evaluate_episode_metrics(pred_eps, gt_df):
    TP, FP = 0, 0
    matched_gt = set()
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
                matched_gt.add(i)
                break
        if matched:
            TP += 1
        else:
            FP += 1
    FN = len(gt_df.index.difference(matched_gt))
    return {
        "Episode_TPR": TP / (TP + FN) if (TP + FN) > 0 else 0,
        "FP/TP": FP / TP if TP > 0 else 0
    }

# === Loop over prediction files ===
threshold = 0.20
all_results = []

for file in glob.glob("predictions_*_long.csv"):
    model_name = os.path.splitext(os.path.basename(file))[0].replace("predictions_", "")
    print(f"\nEvaluating {model_name} at threshold={threshold}")

    pred_df = pd.read_csv(file)
    pred_df.sort_values(by=["Participant", "Date", "Timestamp"], inplace=True)

    time_metrics = evaluate_time_metrics(pred_df, gt_df, threshold)
    episode_metrics = evaluate_episode_metrics(detect_episodes(pred_df, threshold), gt_df)

    all_results.append({"Model": model_name, **time_metrics, **episode_metrics})

# === Save and Plot ===
results_df = pd.DataFrame(all_results)
results_df.to_csv("combined_evaluation_metrics20.csv", index=False)
print("\nSaved combined results to combined_evaluation_metrics.csv")

# === Heatmap ===
plt.figure(figsize=(10, 6))
sns.heatmap(results_df.set_index("Model"), annot=True, cmap="YlGnBu", fmt=".2f")
plt.title("Evaluation Metrics (Threshold = 0.20)")
plt.tight_layout()
plt.show()
