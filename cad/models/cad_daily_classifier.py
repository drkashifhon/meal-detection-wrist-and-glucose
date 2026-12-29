# -*- coding: utf-8 -*-
"""
Created on Tue Apr  1 13:02:35 2025
Updated for saving per-model predictions across 5 folds
@author: kashi
"""

import numpy as np
import wrapt 
import random
import pandas as pd
from collections import defaultdict
from sklearn.model_selection import KFold
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Input, Masking, Bidirectional, GRU, LSTM, Dense, TimeDistributed
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.losses import BinaryCrossentropy
from tensorflow.keras.callbacks import EarlyStopping

# ----------------------------
# Step 1: Load Data
# ----------------------------

file_path = "/path/to/project/cadtrainfold_local_probabilities_v2.csv"
df = pd.read_csv(file_path)
print(df.info())
print(df.head())

# ----------------------------
# Step 2: Prepare daily sequences and labels (downsampled)
# ----------------------------

daily_sequences = defaultdict(list)
daily_labels = defaultdict(list)
daily_timestamps = defaultdict(list)

for (participant, date), group in df.groupby(['Participant', 'Date']):
    group_sorted = group.sort_values('Start Time')
    p_ew_values = group_sorted['P(E_w)'].values[::7]
    labels = group_sorted['Label'].values[::7]
    timestamps = pd.to_datetime(group_sorted['Start Time'].values[::7])
    
    daily_sequences[(participant, date)] = p_ew_values
    daily_labels[(participant, date)] = labels
    daily_timestamps[(participant, date)] = timestamps

# ----------------------------
# Step 3: Prepare 5-fold subject-wise split
# ----------------------------

random.seed(42)
np.random.seed(42)

all_participants = sorted(set(p for p, d in daily_sequences.keys()))
kf = KFold(n_splits=5, shuffle=True, random_state=42)

results = []
all_preds_by_model = defaultdict(list)  # to collect predictions

# ----------------------------
# Step 4: Cross-validation loop
# ----------------------------

for fold_idx, (train_idx, test_idx) in enumerate(kf.split(all_participants)):
    print(f"\n--- Fold {fold_idx+1} ---")

    train_participants = [all_participants[i] for i in train_idx]
    test_participants = [all_participants[i] for i in test_idx]

    train_seqs, test_seqs = [], []
    y_train_seqs, y_test_seqs = [], []
    test_keys = []

    for (participant, date), seq in daily_sequences.items():
        if (participant, date) not in daily_labels:
            continue
        labels = daily_labels[(participant, date)]
        labels = labels[:850]
        if len(labels) < 850:
            labels = np.pad(labels, (0, 850 - len(labels)), 'constant')

        if participant in train_participants:
            train_seqs.append(seq)
            y_train_seqs.append(labels)
        elif participant in test_participants:
            test_seqs.append(seq)
            y_test_seqs.append(labels)
            test_keys.append((participant, date))

    train_concat = np.concatenate(train_seqs)
    train_mean = train_concat.mean()
    train_std = train_concat.std()

    def normalize_and_pad(sequences, mean, std, max_len=850):
        padded = []
        for seq in sequences:
            z_seq = (seq - mean) / std
            z_seq = z_seq[:max_len]
            if len(z_seq) < max_len:
                z_seq = np.pad(z_seq, (0, max_len - len(z_seq)), 'constant')
            padded.append(z_seq)
        return np.array(padded)

    X_train = normalize_and_pad(train_seqs, train_mean, train_std)
    X_test = normalize_and_pad(test_seqs, train_mean, train_std)
    y_train = np.array(y_train_seqs)
    y_test = np.array(y_test_seqs)

    X_train = X_train[..., np.newaxis]
    X_test = X_test[..., np.newaxis]
    y_train = y_train[..., np.newaxis]
    y_test = y_test[..., np.newaxis]

    def build_model(rnn_type='GRU', units=16, input_shape=(850, 1)):
        model = Sequential()
        model.add(Input(shape=input_shape))
        model.add(Masking(mask_value=0.0))
        if rnn_type == 'GRU':
            model.add(Bidirectional(GRU(units, return_sequences=True)))
        elif rnn_type == 'LSTM':
            model.add(Bidirectional(LSTM(units, return_sequences=True)))
        model.add(TimeDistributed(Dense(1, activation='sigmoid')))
        model.compile(optimizer=Adam(0.001),
                      loss=BinaryCrossentropy(),
                      metrics=['accuracy'])
        return model

    for rnn_type in ['GRU', 'LSTM']:
        for units in [8, 16, 32, 64, 128, 256]:
            print(f"Training {rnn_type} with {units} units...")
            model = build_model(rnn_type=rnn_type, units=units)
            history = model.fit(
                X_train, y_train,
                validation_data=(X_test, y_test),
                epochs=50,
                batch_size=128,
                shuffle=True,
                verbose=0,
                callbacks=[EarlyStopping(patience=3, restore_best_weights=True)]
            )

            best_val_loss = min(history.history['val_loss'])
            preds = model.predict(X_test).squeeze(-1)
            binary_preds = (preds > 0.5).astype(np.float32)
            valid_mask = (y_test != 0) | (y_test == 0)
            correct = (binary_preds == y_test.squeeze(-1)).astype(np.float32) * valid_mask.squeeze(-1)
            accuracy = correct.sum() / valid_mask.sum()

            results.append({
                'Fold': fold_idx+1,
                'RNN': rnn_type,
                'Units': units,
                'Val_Loss': best_val_loss,
                'Accuracy': float(accuracy)
            })

            for i, (participant, date) in enumerate(test_keys):
                # Get timestamps for the participant and date
                timestamps = daily_timestamps[(participant, date)]
                for t in range(min(len(timestamps), 850)):
                    all_preds_by_model[f"{rnn_type}_{units}"].append({
                        'Participant': participant,
                        'Date': date,
                        'Timestamp': timestamps[t],
                        'RNN': rnn_type,
                        'Units': units,
                        'PEd': preds[i, t]
                    })

# ----------------------------
# Step 6: Save Summary and Predictions
# ----------------------------

results_df = pd.DataFrame(results).sort_values("Val_Loss")
results_df.to_csv("grid_search_summary.csv", index=False)
print("\n===== Grid Search Results Across Folds =====")
print(results_df)

for model_key, rows in all_preds_by_model.items():
    df_out = pd.DataFrame(rows)
    df_out.to_csv(f"predictions_{model_key}_long.csv", index=False)
    print(f"Saved: predictions_{model_key}_long.csv")
