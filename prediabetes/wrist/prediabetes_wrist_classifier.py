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
from scipy.ndimage import gaussian_filter1d
import gc

# Define constants
SAMPLING_RATE = 32
WINDOW_SIZE = 6 * 60 * SAMPLING_RATE  # 6 minutes
STRIDE = 15 * SAMPLING_RATE  # 15 seconds

# Updated model builder
def build_model():
    model = Sequential([
        tf.keras.layers.Input(shape=(WINDOW_SIZE, 3)),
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
def train_model_in_batches(model, X_train, y_train, batch_size=8, epochs=30, steps_per_epoch=100):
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

# Function to extract ID
def extract_participant_id(filename):
    match = re.search(r'\d+', filename)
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
                    if {"datetime", "x", "y", "z"}.issubset(df.columns):
                        df["datetime"] = pd.to_datetime(df["datetime"], errors='coerce')
                        acc_data[person_id] = df

    for root, _, files in os.walk(events_folder):
        for file in files:
            if file.endswith(".csv"):
                person_id = extract_participant_id(file)
                if person_id:
                    df = pd.read_csv(os.path.join(root, file), low_memory=False)
                    if {"date", "Start_Time", "End_Time"}.issubset(df.columns):
                        df.rename(columns={"date": "event_date", "Start_Time": "start_time", "End_Time": "end_time"}, inplace=True)
                        df["start_time"] = pd.to_datetime(df["event_date"] + " " + df["start_time"], errors='coerce')
                        df["end_time"] = pd.to_datetime(df["event_date"] + " " + df["end_time"], errors='coerce')
                        event_data[person_id] = df

    matching_participants = set(acc_data.keys()) & set(event_data.keys())
    print(f" Matched participants: {len(matching_participants)} → {list(matching_participants)[:5]}")

    return acc_data, event_data, matching_participants

# Modified core function
def create_balanced_windows_with_cnn(acc_data, event_data):
    participants = list(acc_data.keys())
    kf = KFold(n_splits=5, shuffle=True, random_state=42)
    fold_num = 1
    all_labeled_windows = []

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
            acc_df["datetime"] = pd.to_datetime(acc_df["datetime"], errors='coerce')
            event_df["start_time"] = pd.to_datetime(event_df["start_time"], errors='coerce')
            event_df["end_time"] = pd.to_datetime(event_df["end_time"], errors='coerce')

            for current_date in acc_df["datetime"].dt.date.unique():
                daily_acc_df = acc_df[acc_df["datetime"].dt.date == current_date].copy()
                daily_event_df = event_df[event_df["event_date"] == str(current_date)].copy()
                if daily_acc_df.empty or daily_event_df.empty:
                    continue

                daily_acc_df = daily_acc_df.dropna(subset=["x", "y", "z"])
                daily_acc_df = daily_acc_df[~((daily_acc_df["x"] == 0) & (daily_acc_df["y"] == 0) & (daily_acc_df["z"] == 0))]
                if daily_acc_df.empty:
                    continue

                for axis in ["x", "y", "z"]:
                    daily_acc_df[axis] = gaussian_filter1d(daily_acc_df[axis], sigma=20)
                    daily_acc_df[axis] = (daily_acc_df[axis] - daily_acc_df[axis].mean()) / daily_acc_df[axis].std()

                acc_values = daily_acc_df[["x", "y", "z"]].values
                timestamps = daily_acc_df["datetime"].values

                for start_idx in range(0, len(acc_values) - WINDOW_SIZE + 1, STRIDE):
                    end_idx = start_idx + WINDOW_SIZE
                    window_data = acc_values[start_idx:end_idx]
                    window_time = timestamps[start_idx:end_idx]
                    label = 0
                    for _, event in daily_event_df.iterrows():
                        overlap = np.sum((window_time >= event["start_time"]) & (window_time <= event["end_time"]))
                        if overlap / len(window_time) > 0.5:
                            label = 1
                    train_windows.append((person_id, current_date, label, window_data))

        df_train_windows = pd.DataFrame(train_windows, columns=["Participant", "Date", "Label", "Window Data"])
        num_eating = len(df_train_windows[df_train_windows["Label"] == 1])
        if num_eating > 0:
            non_eating_sample = resample(df_train_windows[df_train_windows["Label"] == 0], replace=False, n_samples=num_eating, random_state=42)
            balanced_train_df = pd.concat([df_train_windows[df_train_windows["Label"] == 1], non_eating_sample]).sample(frac=1, random_state=42).reset_index(drop=True)
        else:
            balanced_train_df = df_train_windows

        X_train = np.array(balanced_train_df["Window Data"].tolist()).reshape(-1, WINDOW_SIZE, 3)
        y_train = np.array(balanced_train_df["Label"].tolist())
        model = train_model_in_batches(model, X_train, y_train, batch_size=128, epochs=30, steps_per_epoch=500)

        # Evaluate training accuracy
        train_preds = model.predict(X_train, batch_size=128)[:, 0]
        train_preds_binary = (train_preds > 0.5).astype(int)
        train_acc = np.mean(train_preds_binary == y_train)
        print(f"Training Accuracy: {train_acc:.4f}")

        # Now predict on test participants
        y_test_all = []
        y_test_pred_all = []

        for test_person in test_participants:
            acc_df = acc_data[test_person]
            event_df = event_data[test_person]
            acc_df["datetime"] = pd.to_datetime(acc_df["datetime"], errors='coerce')
            event_df["start_time"] = pd.to_datetime(event_df["start_time"], errors='coerce')
            event_df["end_time"] = pd.to_datetime(event_df["end_time"], errors='coerce')

            for current_date in acc_df["datetime"].dt.date.unique():
                daily_acc_df = acc_df[acc_df["datetime"].dt.date == current_date].copy()
                daily_event_df = event_df[event_df["event_date"] == str(current_date)].copy()
                if daily_acc_df.empty or daily_event_df.empty:
                    continue

                daily_acc_df = daily_acc_df.dropna(subset=["x", "y", "z"])
                daily_acc_df = daily_acc_df[~((daily_acc_df["x"] == 0) & (daily_acc_df["y"] == 0) & (daily_acc_df["z"] == 0))]
                if daily_acc_df.empty:
                    continue

                for axis in ["x", "y", "z"]:
                    daily_acc_df[axis] = gaussian_filter1d(daily_acc_df[axis], sigma=20)
                    daily_acc_df[axis] = (daily_acc_df[axis] - daily_acc_df[axis].mean()) / daily_acc_df[axis].std()

                acc_values = daily_acc_df[["x", "y", "z"]].values
                timestamps = daily_acc_df["datetime"].values

                test_windows = []
                window_times = []
                labels = []

                for start_idx in range(0, len(acc_values) - WINDOW_SIZE + 1, STRIDE):
                    end_idx = start_idx + WINDOW_SIZE
                    window_data = acc_values[start_idx:end_idx]
                    window_time = timestamps[start_idx:end_idx]
                    label = 0
                    for _, event in daily_event_df.iterrows():
                        overlap = np.sum((window_time >= event["start_time"]) & (window_time <= event["end_time"]))
                        if overlap / len(window_time) > 0.5:
                            label = 1
                    test_windows.append(window_data)
                    window_times.append(window_time[0])
                    labels.append(label)

                if test_windows:
                    X_test = np.array(test_windows).reshape(-1, WINDOW_SIZE, 3)
                    preds = model.predict(X_test, batch_size=128)[:, 0]
                    preds_binary = (preds > 0.5).astype(int)

                    y_test_all.extend(labels)
                    y_test_pred_all.extend(preds_binary)

                    for i in range(len(preds)):
                        all_labeled_windows.append({
                            "Participant": test_person,
                            "Date": current_date,
                            "Start Time": window_times[i],
                            "Label": labels[i],
                            "P(E_w)": preds[i]
                        })

        # After all test participants, calculate test accuracy
        y_test_all = np.array(y_test_all)
        y_test_pred_all = np.array(y_test_pred_all)
        test_acc = np.mean(y_test_all == y_test_pred_all)
        print(f"Testing Accuracy: {test_acc:.4f}")

        K.clear_session()
        gc.collect()

    # Save all probabilities
    df_probs = pd.DataFrame(all_labeled_windows)
    df_probs.to_csv("local_probabilities.csv", index=False)

# Main run
base_folder = "/path/to/project/cgm_project/raw_data/prediabetes_data"
acc_data, event_data, matching_participants = read_participant_data_with_filenames(base_folder)

create_balanced_windows_with_cnn(acc_data, event_data)
