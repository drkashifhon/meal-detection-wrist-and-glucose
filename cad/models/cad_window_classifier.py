# Re-importing everything after kernel reset
import os
import re
import pandas as pd
import numpy as np
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv1D, GlobalAveragePooling1D, Dense
from tensorflow.keras.regularizers import l1
from sklearn.utils import resample
from sklearn.model_selection import KFold
from tensorflow.keras import backend as K
import gc

# Define constants
SAMPLING_RATE = 15
WINDOW_SIZE = 6 * 60 * SAMPLING_RATE
STRIDE = 15 * SAMPLING_RATE

# Updated model builder
def build_model():
    model = Sequential([
        tf.keras.layers.Input(shape=(5400, 6)),
        Conv1D(filters=10, kernel_size=44, activation='relu', strides=2, kernel_regularizer=l1(0.01)),
        Conv1D(filters=10, kernel_size=20, activation='relu', strides=2, kernel_regularizer=l1(0.01)),
        Conv1D(filters=10, kernel_size=4, activation='relu', strides=2, kernel_regularizer=l1(0.01)),
        GlobalAveragePooling1D(),
        Dense(200, activation='relu'),
        Dense(1, activation='sigmoid')
    ])
    model.compile(optimizer=tf.keras.optimizers.Adam(learning_rate=0.001), loss='binary_crossentropy', metrics=['accuracy'])
    return model

# New training function with batch control
def train_model_in_batches(model, X_train, y_train, batch_size=128, epochs=30, steps_per_epoch=500):
    total_samples = X_train.shape[0]
    indices = np.arange(total_samples)

    for epoch in range(epochs):
        print(f"\nEpoch {epoch + 1}/{epochs}")
        np.random.shuffle(indices)

        for step in range(steps_per_epoch):
            start_idx = (step * batch_size) % total_samples
            end_idx = min(start_idx + batch_size, total_samples)
            batch_indices = indices[start_idx:end_idx]
            batch_x = X_train[batch_indices]
            batch_y = y_train[batch_indices]
            model.train_on_batch(batch_x, batch_y)

    return model

# Your existing ID extraction function
def extract_participant_id(filename):
    match = re.search(r'P\d+', filename)
    return match.group() if match else None

# Modified version for loading data
def read_participant_data_with_filenames(base_folder):
    acc_folder = os.path.join(base_folder, "acc")
    events_folder = os.path.join(base_folder, "events")
    acc_data, event_data = {}, {}

    for root, _, files in os.walk(acc_folder):
        for file in files:
            if file.endswith(".csv"):
                person_id = extract_participant_id(file)
                if person_id:
                    df = pd.read_csv(os.path.join(root, file), low_memory=False)
                    if {"timestamp", "acc_x", "acc_y", "acc_z", "gyr_x", "gyr_y", "gyr_z"}.issubset(df.columns):
                        df["timestamp"] = pd.to_datetime(df["timestamp"], errors='coerce')
                        acc_data[person_id] = df



    for root, _, files in os.walk(events_folder):
        for file in files:
            if file.endswith(".csv"):
                person_id = extract_participant_id(file)
                if person_id:
                    df = pd.read_csv(os.path.join(root, file), low_memory=False)
                    if {"Date", "Start_Time", "End_Time"}.issubset(df.columns):
                        df.rename(columns={"Date": "event_date", "Start_Time": "start_time", "End_Time": "end_time"}, inplace=True)
                        df["start_time"] = pd.to_datetime(df["event_date"] + " " + df["start_time"], errors='coerce')
                        df["end_time"] = pd.to_datetime(df["event_date"] + " " + df["end_time"], errors='coerce')
                        event_data[person_id] = df

    matching_participants = set(acc_data.keys()) & set(event_data.keys())
    print(f" Matched participants: {len(matching_participants)} → {list(matching_participants)[:5]}")

    return acc_data, event_data, matching_participants

# Modified core function with memory control and training loop
def create_balanced_windows_with_cnn_with_actual_timestamps(acc_data, event_data):
    participants = list(acc_data.keys())
    kf = KFold(n_splits=5, shuffle=True, random_state=42)
    fold_num = 1
    labeled_windows = []

    for train_idx, test_idx in kf.split(participants):
        model = build_model()
        train_participants = [participants[i] for i in train_idx]
        test_participants = [participants[i] for i in test_idx]

        print(f"\n ** Fold {fold_num}: Training on {len(train_participants)} participants, Testing on {len(test_participants)} participants **")
        fold_num += 1

        train_windows = []

        for person_id in train_participants:
            acc_df = acc_data[person_id]
            event_df = event_data[person_id]
            acc_df["timestamp"] = pd.to_datetime(acc_df["timestamp"], errors='coerce')
            event_df["start_time"] = pd.to_datetime(event_df["start_time"], errors='coerce')
            event_df["end_time"] = pd.to_datetime(event_df["end_time"], errors='coerce')

            for current_date in acc_df["timestamp"].dt.date.unique():
                daily_acc_df = acc_df[acc_df["timestamp"].dt.date == current_date].copy()
                daily_event_df = event_df[event_df["event_date"] == str(current_date)].copy()
                if daily_acc_df.empty or daily_event_df.empty:
                    continue

                start_time_day = daily_acc_df["timestamp"].iloc[0]
                acc_values = daily_acc_df[["acc_x", "acc_y", "acc_z", "gyr_x", "gyr_y", "gyr_z"]].values
                timestamps = daily_acc_df["timestamp"].values

                for start_idx in range(0, len(acc_values) - WINDOW_SIZE + 1, STRIDE):
                    end_idx = start_idx + WINDOW_SIZE
                    window_data = acc_values[start_idx:end_idx]
                    window_time = timestamps[start_idx:end_idx]
                    label = 0
                    for _, event in daily_event_df.iterrows():
                        overlap = np.sum((window_time >= event["start_time"]) & (window_time <= event["end_time"]))
                        if overlap / len(window_time) > 0.5:
                            label = 1
                    actual_start_time = window_time[0]
                    train_windows.append((person_id, current_date, actual_start_time, label, window_data))

        df_train_windows = pd.DataFrame(train_windows, columns=["Participant", "Date", "Start Time", "Label", "Window Data"])
        num_eating = len(df_train_windows[df_train_windows["Label"] == 1])
        if num_eating > 0:
            non_eating_sample = resample(df_train_windows[df_train_windows["Label"] == 0], replace=False, n_samples=num_eating, random_state=42)
            balanced_train_df = pd.concat([df_train_windows[df_train_windows["Label"] == 1], non_eating_sample]).sample(frac=1, random_state=42).reset_index(drop=True)
        else:
            balanced_train_df = df_train_windows

        X_train = np.array(balanced_train_df["Window Data"].tolist()).reshape(-1, 5400, 6)
        y_train = np.array(balanced_train_df["Label"].tolist())
        model = train_model_in_batches(model, X_train, y_train, batch_size=128, epochs=30, steps_per_epoch=500)

        for test_person in test_participants:
            test_acc_df = acc_data[test_person]
            test_event_df = event_data[test_person]
            test_acc_df["timestamp"] = pd.to_datetime(test_acc_df["timestamp"], errors='coerce')
            test_event_df["start_time"] = pd.to_datetime(test_event_df["start_time"], errors='coerce')
            test_event_df["end_time"] = pd.to_datetime(test_event_df["end_time"], errors='coerce')

            for current_date in test_acc_df["timestamp"].dt.date.unique():
                daily_acc_df = test_acc_df[test_acc_df["timestamp"].dt.date == current_date].copy()
                daily_event_df = test_event_df[test_event_df["event_date"] == str(current_date)].copy()
                if daily_acc_df.empty or daily_event_df.empty:
                    continue

                acc_values = daily_acc_df[["acc_x", "acc_y", "acc_z", "gyr_x", "gyr_y", "gyr_z"]].values
                timestamps = daily_acc_df["timestamp"].values

                test_windows_data = []
                for start_idx in range(0, len(acc_values) - WINDOW_SIZE + 1, STRIDE):
                    end_idx = start_idx + WINDOW_SIZE
                    window_data = acc_values[start_idx:end_idx]
                    window_time = timestamps[start_idx:end_idx]
                    label = 0
                    for _, event in daily_event_df.iterrows():
                        overlap = np.sum((window_time >= event["start_time"]) & (window_time <= event["end_time"]))
                        if overlap / len(window_time) > 0.5:
                            label = 1
                    actual_start_time = window_time[0]
                    test_windows_data.append((test_person, current_date, actual_start_time, window_data, label))

                if len(test_windows_data) == 0:
                    continue

                X_test = np.array([w[3] for w in test_windows_data]).reshape(-1, 5400, 6)
                p_e_w_values = model.predict(X_test, batch_size=128)[:, 0]

                for i, p_e_w in enumerate(p_e_w_values):
                    labeled_windows.append({
                        "Participant": test_windows_data[i][0],
                        "Date": test_windows_data[i][1],
                        "Start Time": test_windows_data[i][2],  # now true timestamp
                        "Label": test_windows_data[i][4],
                        "P(E_w)": p_e_w
                    })
        K.clear_session()
        gc.collect()

    return labeled_windows


base_folder = "/path/to/project/cgm_project/raw_data/processed_cad_data"
acc_data, event_data, matching_participants = read_participant_data_with_filenames(base_folder)

# Generate local probabilities P(E_w)
labeled_data_with_probabilities = create_balanced_windows_with_cnn_with_actual_timestamps(acc_data, event_data)

# Convert to DataFrame and save
df_local_probabilities = pd.DataFrame(labeled_data_with_probabilities)
df_local_probabilities.to_csv("cadtrainfold_local_probabilities_v2.csv", index=False)
