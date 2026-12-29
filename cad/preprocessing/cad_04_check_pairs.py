"""
CHECKING MISSING , MATACHING FILES, NON MATCHING

"""
import os
import re
import pandas as pd

def extract_participant_id(filename):
    """Extracts participant ID like 'PXXXX' from filename."""
    match = re.search(r'P\d+', filename)
    return match.group() if match else None

def read_participant_data_with_filenames(base_folder):
    acc_folder = os.path.join(base_folder, "acc")
    events_folder = os.path.join(base_folder, "events")

    acc_data, event_data, file_matches = {}, {}, []

    acc_files = {}
    for root, _, files in os.walk(acc_folder):
        for file in files:
            if file.endswith(".csv"):
                acc_files[file] = os.path.join(root, file)

    event_files = {}
    for root, _, files in os.walk(events_folder):
        for file in files:
            if file.endswith(".csv"):
                event_files[file] = os.path.join(root, file)

    acc_ids = set()
    print("\n🔍 Checking Accelerometer Files for Missing or Invalid Timestamps...\n")

    for acc_file, acc_path in acc_files.items():
        person_id = extract_participant_id(acc_file)
        if person_id:
            try:
                df = pd.read_csv(acc_path, low_memory=False)
                required_cols = {"timestamp", "acc_x", "acc_y", "acc_z", "gyr_x", "gyr_y", "gyr_z"}

                if not required_cols.issubset(df.columns):
                    print(f"⚠ Skipping {acc_file}: missing required sensor columns.")
                    continue

                if df.empty or df["timestamp"].isnull().all():
                    print(f"❌ {acc_file}: timestamp column is entirely empty or file has no data.")
                    continue

                df["timestamp"] = pd.to_datetime(df["timestamp"], errors='coerce')

                if df["timestamp"].isna().all():
                    print(f"❌ {acc_file}: all timestamps failed parsing.")
                    continue

                if df["timestamp"].isna().sum() > 0:
                    print(f"⚠ {acc_file}: {df['timestamp'].isna().sum()} invalid timestamps (NaT).")
                    print(df[df["timestamp"].isna()].head(2))

                nan_counts = df[["acc_x", "acc_y", "acc_z", "gyr_x", "gyr_y", "gyr_z"]].isna().sum()
                if nan_counts.sum() > 0:
                    print(f"⚠ {acc_file}: NaN values in sensor data:")
                    print(nan_counts[nan_counts > 0])

                acc_data[person_id] = df
                acc_ids.add(person_id)

            except Exception as e:
                print(f"❌ Failed to read ACC file for {person_id}: {e}")

    event_ids = set()
    print("\n🔍 Checking Event Files for Missing or Invalid Data...\n")

    for event_file, event_path in event_files.items():
        person_id = extract_participant_id(event_file)
        if person_id:
            try:
                df = pd.read_csv(event_path, low_memory=False)

                if df.empty:
                    print(f"❌ {event_file}: event file is empty.")
                    continue

                required_cols = {"Date", "Start_Time", "End_Time"}
                if not required_cols.issubset(df.columns):
                    print(f"⚠ Skipping {event_file}: missing required event columns.")
                    continue

                if df[["Date", "Start_Time", "End_Time"]].isnull().any(axis=1).sum() > 0:
                    print(f"⚠ {event_file}: {df[['Date', 'Start_Time', 'End_Time']].isnull().sum().to_dict()} nulls found.")

                df.rename(columns={"Date": "event_date", "Start_Time": "start_time", "End_Time": "end_time"}, inplace=True)
                df["start_time"] = pd.to_datetime(df["event_date"] + " " + df["start_time"], errors='coerce')
                df["end_time"] = pd.to_datetime(df["event_date"] + " " + df["end_time"], errors='coerce')

                if df["start_time"].isna().sum() > 0 or df["end_time"].isna().sum() > 0:
                    print(f"⚠ {event_file}: invalid datetime parsing:")
                    print(df[df["start_time"].isna() | df["end_time"].isna()][["event_date", "start_time", "end_time"]].head(2))

                event_data[person_id] = df
                event_ids.add(person_id)

            except Exception as e:
                print(f"❌ Failed to read event file for {person_id}: {e}")

    matching_participants = acc_ids & event_ids
    unmatched_acc = acc_ids - event_ids
    unmatched_event = event_ids - acc_ids

    print("\n✅ Matched Participants:")
    for pid in sorted(matching_participants):
        print(f" - {pid}")

    print("\n❌ ACC Files Without Matching Event Files:")
    for pid in sorted(unmatched_acc):
        print(f" - {pid}")

    print("\n❌ Event Files Without Matching ACC Files:")
    for pid in sorted(unmatched_event):
        print(f" - {pid}")

    print(f"\n📊 Summary:")
    print(f" - Total ACC Participants: {len(acc_ids)}")
    print(f" - Total Event Participants: {len(event_ids)}")
    print(f" - Matched Participants: {len(matching_participants)}")

    return acc_data, event_data, matching_participants

# 👉 Set your base folder path
base_folder = r"/path/to/project/cgm_project/raw_data/processed_cad_data"
acc_data, event_data, matching_participants = read_participant_data_with_filenames(base_folder)
