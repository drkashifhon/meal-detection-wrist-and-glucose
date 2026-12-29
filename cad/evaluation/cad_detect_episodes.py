# -*- coding: utf-8 -*-
"""
Hysteresis-based Eating Episode Detector
Using P(E_w) predictions to generate episodes
@author: kashi
"""

import pandas as pd

# === Load model predictions ===
df = pd.read_csv("cadtrainfold_local_probabilities_v2.csv")
df.sort_values(by=["Participant", "Date", "Start Time"], inplace=True)

# === Detection thresholds ===
TS = 0.9  # Start threshold (adjustable)
TE = 0.5  # End threshold (adjustable)

# === Storage for all detected episodes ===
all_detected_episodes = []

# === Process per participant and date ===
for (pid, date), group in df.groupby(["Participant", "Date"]):
    pe_series = group["P(E_w)"].values
    start_times = pd.to_datetime(group["Start Time"]).values
    T = len(pe_series)
    t = 0
    local_episodes = []

    if T == 0:
        continue

    print(f"\n Processing {pid} on {date} | P(E_w) range: {pe_series.min():.2f} – {pe_series.max():.2f}")

    while t < T:
        while t < T and pe_series[t] < TS:
            t += 1
        if t >= T:
            break

        start_idx = t
        while t < T and pe_series[t] >= TE:
            t += 1
        end_idx = t

        local_episodes.append({
            "Participant": pid,
            "Date": date,
            "Start Time": start_times[start_idx],
            "End Time": start_times[end_idx - 1] + pd.Timedelta(seconds=360)
  # Add 6 min window
        })

    print(f" Detected {len(local_episodes)} raw episodes for {pid} on {date}")
    all_detected_episodes.extend(local_episodes)

# === Merge episodes with ≤ 1 min gap ===
merged = []
for ep in all_detected_episodes:
    if not merged:
        merged.append(ep)
    else:
        last = merged[-1]
        if ep["Participant"] == last["Participant"] and ep["Date"] == last["Date"]:
            gap = ep["Start Time"] - last["End Time"]
            if gap <= pd.Timedelta(seconds=30):
                last["End Time"] = ep["End Time"]
            else:
                merged.append(ep)
        else:
            merged.append(ep)

print(f"\n Total merged episodes: {len(merged)}")

# === Filter episodes shorter than 5 minutes ===
# Keep episodes between 1 and 45 minutes (as in real meals)
final_episodes = [
    ep for ep in merged 
    if pd.Timedelta(seconds=60) <= (ep["End Time"] - ep["Start Time"]) <= pd.Timedelta(minutes=45)
]

print(f" Final valid episodes after filtering (<5 min): {len(final_episodes)}")

# === Convert to DataFrame and Save (optional) ===
df_episodes = pd.DataFrame(final_episodes)
df_episodes.to_csv("detected_episodes.csv", index=False)
print(" Saved to detected_episodes.csv")
