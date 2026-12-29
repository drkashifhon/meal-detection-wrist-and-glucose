# -*- coding: utf-8 -*-
"""
Created on Thu Mar 27 12:13:08 2025

@author: kashi
"""

import pandas as pd
import numpy as np

# Load predicted episodes and ground truth meals
predicted_df = pd.read_csv("detected_episodes.csv")
ground_truth_df = pd.read_csv("combined_events.csv")


# Combine date and time for ground truth into single datetime fields
ground_truth_df["GT_Start"] = pd.to_datetime(ground_truth_df["Date"] + " " + ground_truth_df["Start_Time"])
ground_truth_df["GT_End"] = pd.to_datetime(ground_truth_df["Date"] + " " + ground_truth_df["End_Time"])

# Parse predicted start and end times
predicted_df["Start Time"] = pd.to_datetime(predicted_df["Start Time"])
predicted_df["End Time"] = pd.to_datetime(predicted_df["End Time"])

# Store results
true_positives = []
false_positives = []
matched_gt_indices = set()
start_errors = []
end_errors = []

# Evaluate predictions
for i, pred in predicted_df.iterrows():
    pid = pred["Participant"]
    date = str(pred["Date"])
    p_start = pred["Start Time"]
    p_end = pred["End Time"]

    # Filter ground truth for the same participant and date
    gt_day = ground_truth_df[(ground_truth_df["Participant"] == pid) &
                             (ground_truth_df["Date"] == date)]

    matched = False
    for j, gt in gt_day.iterrows():
        gt_start = gt["GT_Start"]
        gt_end = gt["GT_End"]

        # Check for ≥1 second overlap
        latest_start = max(p_start, gt_start)
        earliest_end = min(p_end, gt_end)
        overlap = (earliest_end - latest_start).total_seconds()

        if overlap >= 1:
            matched = True
            matched_gt_indices.add(j)

            # Record boundary error (in minutes)
            start_errors.append((p_start - gt_start).total_seconds() / 60)
            end_errors.append((p_end - gt_end).total_seconds() / 60)
            break

    if matched:
        true_positives.append(i)
    else:
        false_positives.append(i)

# Count false negatives
all_gt_indices = ground_truth_df.index
false_negatives = len(all_gt_indices.difference(matched_gt_indices))

# Compute metrics
TP = len(true_positives)
FP = len(false_positives)
FN = false_negatives

precision = TP / (TP + FP) if (TP + FP) > 0 else 0
recall = TP / (TP + FN) if (TP + FN) > 0 else 0
f1_score = 2 * (precision * recall) / (precision + recall) if (precision + recall) > 0 else 0
fp_per_tp = FP / TP if TP > 0 else 0

# Boundary metrics
start_mean = np.mean(start_errors) if start_errors else 0
start_std = np.std(start_errors) if start_errors else 0
end_mean = np.mean(end_errors) if end_errors else 0
end_std = np.std(end_errors) if end_errors else 0

metrics = {
    "TP": TP,
    "FP": FP,
    "FN": FN,
    "Precision": precision,
    "Recall (TPR)": recall,
    "F1 Score": f1_score,
    "FP/TP": fp_per_tp,
    "Start Error Mean ± Std (min)": f"{start_mean:.2f} ± {start_std:.2f}",
    "End Error Mean ± Std (min)": f"{end_mean:.2f} ± {end_std:.2f}",
}

metrics


