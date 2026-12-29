# -*- coding: utf-8 -*-
"""
Created on Tue Apr  8 14:13:45 2025
@author: kashi
"""

import os
import gc
import numpy as np
import pandas as pd
from datetime import timedelta
from sklearn.model_selection import KFold
from sklearn.utils import resample
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv1D, GlobalAveragePooling1D, Dense, Input
from tensorflow.keras.regularizers import l1
from tensorflow.keras import backend as K

# ===========================
# Config
# ===========================
WINDOW_SIZE = 3  # 15 minutes = 3 CGM points
STRIDE = 1       # 5 minutes stride = 1 step
OVERLAP_THRESHOLD = 0.5

# ===========================
# Model
# ===========================
def build_cgm_model():
    model = Sequential([
        Input(shape=(WINDOW_SIZE, 1)),
        Conv1D(filters=32, kernel_size=2, activation='relu', kernel_regularizer=l1(0.01)),
        Conv1D(filters=32, kernel_size=2, activation='relu', kernel_regularizer=l1(0.01)),
        GlobalAveragePooling1D(),
        Dense(32, activation='relu'),
        Dense(1, activation='sigmoid')
    ])
    model.compile(optimizer='adam', loss='binary_crossentropy', metrics=['accuracy'])
    return model

# ===========================
# CGM + Event Loaders
# ===========================
def load_cgm(file_path):
    df = pd.read_csv(file_path)
    df['datetime'] = pd.to_datetime(df['datetime'], errors='coerce')
    df = df[df['datetime'].notna()]
    df['datetime'] = df['datetime'].apply(lambda x: x.replace(tzinfo=None))
    df = df.set_index('datetime')
    return df

def load_events(file_path):
    df = pd.read_csv(file_path)
    df['meal_time'] = pd.to_datetime(df['date'] + ' ' + df['meal'], errors='coerce')
    df = df[df['meal_time'].notna()]
    df['meal_time'] = df['meal_time'].apply(lambda x: x.replace(tzinfo=None))
    return [(t - timedelta(minutes=5), t + timedelta(hours=1)) for t in df['meal_time']]

# ===========================
# Sliding window generator
# ===========================
def create_windows(df_cgm, meal_windows):
    windows = []
    idx = df_cgm.index
    for i in range(0, len(idx) - WINDOW_SIZE + 1, STRIDE):
        start = idx[i]
        end = idx[i + WINDOW_SIZE - 1]
        window_time = df_cgm.index[i:i+WINDOW_SIZE]
        glucose_vals = df_cgm.iloc[i:i+WINDOW_SIZE]['glucose'].values
        if len(glucose_vals) != WINDOW_SIZE:
            continue

        overlap = 0
        for mw_start, mw_end in meal_windows:
            latest_start = max(start, mw_start)
            earliest_end = min(end, mw_end)
            sec_overlap = (earliest_end - latest_start).total_seconds()
            if sec_overlap > 0:
                overlap = max(overlap, sec_overlap)
        label = 1 if overlap >= (OVERLAP_THRESHOLD * 15 * 60) else 0

        windows.append({
            'start_time': start,
            'glucose_values': glucose_vals,
            'label': label
        })

    return windows

# ===========================
# Main pipeline
# ===========================
def run_cgm_pipeline(base_folder, participant_ids):
    all_data = {}
    for pid in participant_ids:
        cgm_file = os.path.join(base_folder, 'cgm', f'Dexcom_{pid}.csv')
        event_file = os.path.join(base_folder, 'events', f'Food_Log_{pid}.csv')
        if not os.path.exists(cgm_file) or not os.path.exists(event_file):
            continue
        df_cgm = load_cgm(cgm_file)
        meal_windows = load_events(event_file)
        windows = create_windows(df_cgm, meal_windows)
        all_data[pid] = windows

    kf = KFold(n_splits=5, shuffle=True, random_state=42)
    participant_list = list(all_data.keys())
    all_probabilities = []

    for fold, (train_idx, test_idx) in enumerate(kf.split(participant_list), 1):
        print(f"\n=== Fold {fold} ===")
        train_pids = [participant_list[i] for i in train_idx]
        test_pids = [participant_list[i] for i in test_idx]

        # Collect and balance train data
        train_windows = []
        for pid in train_pids:
            train_windows.extend(all_data[pid])
        df_train = pd.DataFrame(train_windows)

        pos = df_train[df_train['label'] == 1]
        neg = df_train[df_train['label'] == 0]
        if len(pos) == 0:
            print(f"No eating windows in training set for fold {fold}")
            continue
        neg_balanced = resample(neg, replace=False, n_samples=len(pos), random_state=42)
        df_train_balanced = pd.concat([pos, neg_balanced]).sample(frac=1, random_state=42)

        X_train = np.stack(df_train_balanced['glucose_values'].values).reshape(-1, WINDOW_SIZE, 1)
        y_train = df_train_balanced['label'].values

        # Train model
        model = build_cgm_model()
        model.fit(X_train, y_train, batch_size=32, epochs=20, verbose=1)

        # Evaluate and store predictions
        for pid in test_pids:
            test_windows = all_data[pid]
            df_test = pd.DataFrame(test_windows)
            if df_test.empty:
                continue
            X_test = np.stack(df_test['glucose_values'].values).reshape(-1, WINDOW_SIZE, 1)
            y_test = df_test['label'].values
            preds = model.predict(X_test).squeeze()

            for i in range(len(df_test)):
                all_probabilities.append({
                    'Participant': pid,
                    'Date': df_test.iloc[i]['start_time'].date(),
                    'Start Time': df_test.iloc[i]['start_time'].time(),
                    'Label': df_test.iloc[i]['label'],
                    'P(E_w)': preds[i]
                })

        K.clear_session()
        gc.collect()

    # Save local probabilities
    df_probs = pd.DataFrame(all_probabilities)
    df_probs.sort_values(by=['Participant', 'Date', 'Start Time'], inplace=True)
    output_path = os.path.join(base_folder, 'CGM_local_probabilities.csv')
    df_probs.to_csv(output_path, index=False)
    print(f"\n✅ Local probabilities saved to: {output_path}")

# === MAIN ===
if __name__ == "__main__":
    base_folder = r'D:\PROJECT\pred_data'
    pid = ['IDA', 'IDB', 'IDC', 'IDD', 'IDE', 'IDF', 'IDG', 'IDH', 'IDI', 'IDJ', 'IDK', 'IDL', 'IDN']
    run_cgm_pipeline(base_folder, pid)
