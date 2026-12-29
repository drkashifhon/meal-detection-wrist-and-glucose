import pandas as pd
import numpy as np
from datetime import timedelta
import matplotlib.pyplot as plt
import seaborn as sns

# === Load model predictions and ground truth ===
pred_df = pd.read_csv("CGM_local_probabilities.csv")
gt_df = pd.read_csv("final_cleaned_gt_meal_windows.csv")

# --- Normalize participant IDs first ---
pred_df["Participant"] = pred_df["Participant"].astype(str).str.zfill(3)
gt_df["Participant"] = gt_df["Participant"].astype(str).str.zfill(3)

# ✅ Now filter participants
selected_participants = ['IDA', 'IDB', 'IDC', 'IDD', 'IDE', 'IDF', 'IDH', 'IDI', 'IDJ', 'IDK', 'IDL', 'IDN']
pred_df = pred_df[pred_df["Participant"].isin(selected_participants)]
gt_df = gt_df[gt_df["Participant"].isin(selected_participants)]

# --- Parse dates ---
pred_df["Date"] = pd.to_datetime(pred_df["Date"], errors='coerce')
gt_df["Date"] = pd.to_datetime(gt_df["Date"], errors='coerce')
pred_df["Start Time"] = pd.to_datetime(pred_df["Date"].astype(str) + " " + pred_df["Start Time"].astype(str), errors='coerce')
gt_df["GT_Start"] = pd.to_datetime(gt_df["GT_Start"], errors='coerce')
gt_df["GT_End"] = pd.to_datetime(gt_df["GT_End"], errors='coerce')

# --- Match on (Participant, Date) ---
pred_keys = set(zip(pred_df["Participant"], pred_df["Date"].dt.date))
gt_keys = set(zip(gt_df["Participant"], gt_df["Date"].dt.date))
matching_keys = pred_keys & gt_keys

# --- Filter matched rows ---
pred_df = pred_df[pred_df.apply(lambda row: (row["Participant"], row["Date"].date()) in matching_keys, axis=1)].copy()
gt_df = gt_df[gt_df.apply(lambda row: (row["Participant"], row["Date"].date()) in matching_keys, axis=1)].copy()

# --- Optional: reindex GT ---
gt_df.set_index(["Participant", "Date"], inplace=True)
gt_df.sort_index(inplace=True)

# --- Debug output ---
print("✅ Matched participant-date pairs:", len(matching_keys))
print("✅ Prediction range:", pred_df['Start Time'].min(), "→", pred_df['Start Time'].max())
print("✅ GT event range:", gt_df['GT_Start'].min(), "→", gt_df['GT_End'].max())




# === Episode detection ===
def detect_episodes(df, TS, TE):
    episodes = []
    for (pid, date), group in df.groupby(["Participant", "Date"]):
        pe = group["P(E_w)"].values
        times = group["Start Time"].values
        T, t = len(pe), 0
        while t < T:
            while t < T and pe[t] < TS: t += 1
            if t >= T: break
            start = times[t]
            while t < T and pe[t] >= TE: t += 1
            end = times[t - 1] + pd.Timedelta(minutes=5)
            episodes.append({"Participant": pid, "Date": date, "Start": start, "End": end})
    return episodes

def merge_and_filter(episodes, min_dur=60, max_dur=2700, merge_gap=60):
    merged = []
    for ep in episodes:
        if not merged:
            merged.append(ep)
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
        key = (pid, date)
        if key not in gt_df.index:
            print(f"⚠️ No GT for PID={pid}, Date={date}")
            FP += 1
            continue

        gt_day = gt_df.loc[key]
        if isinstance(gt_day, pd.Series):
            gt_day = gt_day.to_frame().T

        matched = False
        for i, gt in gt_day.iterrows():
            latest = max(ep["Start"], gt["GT_Start"])
            earliest = min(ep["End"], gt["GT_End"])
            if (earliest - latest).total_seconds() >= 1:
                matched = True
                start_errs.append((ep["Start"] - gt["GT_Start"]).total_seconds() / 60)
                end_errs.append((ep["End"] - gt["GT_End"]).total_seconds() / 60)
                matched_gt.add(i)  # Still mark GT as matched to avoid double TP count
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
TS_vals = [0.9, 0.85, 0.8, 0.75, 0.7, 0.65, 0.6, 0.5]
TE_vals = [0.5, 0.4, 0.3, 0.2, 0.1]
results = []

for TS in TS_vals:
    for TE in TE_vals:
        print(f"\n🔎 Testing TS={TS}, TE={TE}")
        raw_eps = detect_episodes(pred_df, TS, TE)
        print(f"→ Detected {len(raw_eps)} raw episodes")
        final_eps = merge_and_filter(raw_eps)
        metrics = evaluate(final_eps, gt_df)
        print(metrics)
        results.append({"TS": TS, "TE": TE, **metrics})

# Save + visualize
results_df = pd.DataFrame(results)
results_df.to_csv("predthreshold_sweep_results.csv", index=False)
print("\n✅ Sweep finished. Results saved to predthreshold_sweep_results.csv")

# === Plot Heatmaps ===
results_df[["Start_Mean", "Start_Std"]] = results_df["Start Error (min)"].str.extract(r'([-+]?\d*\.?\d+) ± (\d*\.?\d+)').astype(float)
results_df[["End_Mean", "End_Std"]] = results_df["End Error (min)"].str.extract(r'([-+]?\d*\.?\d+) ± (\d*\.?\d+)').astype(float)

plt.figure(figsize=(16, 12))
plt.subplot(2, 2, 1)
sns.heatmap(results_df.pivot(index="TS", columns="TE", values="Recall (TPR)"), annot=True, cmap="YlGn", fmt=".2f")
plt.title("(TPR)")

plt.subplot(2, 2, 2)
sns.heatmap(results_df.pivot(index="TS", columns="TE", values="FP/TP"), annot=True, cmap="rocket_r", fmt=".2f")
plt.title("FP/TP Ratio")

plt.subplot(2, 2, 3)
sns.heatmap(results_df.pivot(index="TS", columns="TE", values="Start_Mean"), annot=results_df.pivot(index="TS", columns="TE", values="Start Error (min)"), fmt="", cmap="coolwarm")
plt.title("Start Error Mean ± Std (min)")

plt.subplot(2, 2, 4)
sns.heatmap(results_df.pivot(index="TS", columns="TE", values="End_Mean"), annot=results_df.pivot(index="TS", columns="TE", values="End Error (min)"), fmt="", cmap="coolwarm")
plt.title("End Error Mean ± Std (min)")

plt.tight_layout()
plt.show()
