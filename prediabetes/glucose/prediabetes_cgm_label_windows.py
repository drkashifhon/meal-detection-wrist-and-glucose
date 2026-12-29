# -*- coding: utf-8 -*-
"""
Created on Thu Apr 10 14:04:46 2025

@author: kashi
"""

import pandas as pd
import os
from glob import glob
import re
import pandas as pd
from datetime import timedelta


# Path to the folder containing CSV files
cgm_merged_path = r'D:\PROJECT\pred_data\cgm\cgm_merged.csv'  # <-- change this to your folder path
event_merged_path = r'D:\PROJECT\pred_data\events\events_merged.csv'


# === Config ===
WINDOW_SIZE_MINUTES = 15
STRIDE_MINUTES = 5

# === Load and clean CGM data (merged) ===
def load_merged_cgm(file_path):
    df = pd.read_csv(file_path)
    df['datetime'] = pd.to_datetime(df['datetime'], errors='coerce')
    df = df[df['datetime'].notna()]
    df = df[df['glucose'].notna()]
    df['datetime'] = df['datetime'].dt.floor('min')
    return df

# === Load and extract meal windows from merged event data ===
def load_merged_events(file_path):
    df = pd.read_csv(file_path)
    df['meal'] = pd.to_datetime(df['meal'], errors='coerce')
    df = df[df['meal'].notna()]
    df['meal_window_start'] = df['meal'] - timedelta(minutes=5)
    df['meal_window_end'] = df['meal'] + timedelta(hours=1)
    return df

# === Create labeled windows from merged CGM and events ===
def create_labeled_windows_from_merged(cgm_df, event_df):
    result_windows = []
    participants = cgm_df['Participant'].unique()
    
    for pid in participants:
        pid_cgm = cgm_df[cgm_df['Participant'] == pid].sort_values('datetime')
        pid_events = event_df[event_df['Participant'] == pid]

        # Generate 15-min windows with 5-min stride
        start_time = pid_cgm['datetime'].min()
        end_time = pid_cgm['datetime'].max()
        current_start = start_time

        while current_start + timedelta(minutes=WINDOW_SIZE_MINUTES) <= end_time:
            current_end = current_start + timedelta(minutes=WINDOW_SIZE_MINUTES)
            window_df = pid_cgm[(pid_cgm['datetime'] >= current_start) & (pid_cgm['datetime'] < current_end)]

            if len(window_df) >= 3:
                # Determine if window overlaps with any meal window
                label = 0
                for _, row in pid_events.iterrows():
                    if current_start <= row['meal_window_end'] and current_end >= row['meal_window_start']:
                        label = 1
                        break

                result_windows.append({
                    'Participant': pid,
                    'Start Time': current_start,
                    'End Time': current_end,
                    'Num_CGM_Points': len(window_df),
                    'Glucose_Values': window_df['glucose'].tolist(),
                    'Label': label
                })

            current_start += timedelta(minutes=STRIDE_MINUTES)

    return pd.DataFrame(result_windows)

# Load and process
cgm_df = load_merged_cgm(cgm_merged_path)
event_df = load_merged_events(event_merged_path)
labeled_windows_df = create_labeled_windows_from_merged(cgm_df, event_df)
# Save to file
output_path = r"D:\PROJECT\pred_data\labeled_cgm_windows.csv"
labeled_windows_df.to_csv(output_path, index=False)

