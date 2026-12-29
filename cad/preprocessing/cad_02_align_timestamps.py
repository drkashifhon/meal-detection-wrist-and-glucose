# -*- coding: utf-8 -*-
"""
Created on Mon Mar 17 12:35:15 2025

@author: kashi
Timestamp conversion in cad data set processing
Extracted START Time from event file and  Estimated Reference Date finding
"""

import os
import re
import pandas as pd

#  Define base directories
base_folder = r"D:\PROJECT\cad dataset\gen data"
acc_folder = os.path.join(base_folder, "CSV")
events_folder = os.path.join(base_folder, "events")
output_folder = os.path.join(base_folder, "processed_data")


#  Ensure output folder exists
os.makedirs(output_folder, exist_ok=True)

#  Function to find the corresponding `.txt` event file
def find_event_file(person_folder):
    event_person_folder = os.path.join(events_folder, os.path.basename(person_folder))
    if os.path.exists(event_person_folder):
        for file in os.listdir(event_person_folder):
            if file.endswith(".txt"):  # Looking for event `.txt` files
                return os.path.join(event_person_folder, file)
    return None

#  Function to extract `START` timestamp from the event `.txt` file
def get_start_datetime(event_file):
    try:
        with open(event_file, "r", encoding="utf-8") as f:
            for line in f:
                match = re.search(r"START\s+([\d-]+\s+[\d:]+)", line)
                if match:
                    start_time = pd.to_datetime(match.group(1), format='%Y-%m-%d %H:%M:%S')  
                    print(f" Extracted START Time: {start_time} from {event_file}")
                    return start_time
    except Exception as e:
        print(f" Error reading event file {event_file}: {e}")

    return None  # Return None if no start time is found

#  Function to process each person's folder
def process_person_folder(person_folder):
    person_name = os.path.basename(person_folder)

    # Find corresponding event file (.txt)
    event_file = find_event_file(person_folder)
    if not event_file:
        print(f" No event file found for {person_name}. Skipping.")
        return

    # Extract `START` timestamp from event file
    start_time = get_start_datetime(event_file)
    if start_time is None:
        print(f"Could not determine start time for {person_name}. Skipping.")
        return

    # Process all CSV files in the person's folder
    for file in os.listdir(person_folder):
        if file.endswith(".csv"):
            file_path = os.path.join(person_folder, file)
            print(f" Processing {file_path}")

            try:
                #  **Step 1: Detect separator automatically**
                with open(file_path, 'r', encoding='utf-8') as f:
                    first_line = f.readline()
                    separator = ',' if ',' in first_line else '\t'
                    print(f" Detected Separator: '{separator}'")

                #  **Step 2: Read the CSV with the detected separator and SKIP the second row (units)**
                df = pd.read_csv(file_path, sep=separator, encoding='utf-8', low_memory=False, skiprows=[1])

                #  **Step 3: Identify the timestamp column**
                timestamp_col = next((col for col in df.columns if "timestamp" in col.lower()), None)

                if not timestamp_col:
                    print(f" No timestamp column found in {file}. Skipping.")
                    continue

                #  **Step 4: Convert timestamp to numeric**
                df[timestamp_col] = pd.to_numeric(df[timestamp_col], errors="coerce")

                #  **Step 5: Compute Offset Based on Estimated Epoch**
                timestamp_min = df[timestamp_col].min()
                estimated_epoch = start_time - pd.to_timedelta(timestamp_min, unit="s")
                print(f" Using Estimated Reference Date: {estimated_epoch}")

                # **Step 6: Apply Correct Offset While Preserving 15Hz**
                df[timestamp_col] = estimated_epoch + pd.to_timedelta(df[timestamp_col], unit="s")

                #  **Step 7: Ensure 15Hz Regular Interval**
                df[timestamp_col] = start_time + pd.to_timedelta(df.index * (1/15), unit="s")

                #  **Step 8: Save the processed data correctly (Keep all columns intact)**
                person_output_folder = os.path.join(output_folder, person_name)
                os.makedirs(person_output_folder, exist_ok=True)

                output_file_path = os.path.join(person_output_folder, file)
                df.to_csv(output_file_path, index=False, sep=',', encoding='utf-8')

                print(f" Saved processed file to {output_file_path}")

            except Exception as e:
                print(f" Error processing {file}: {e}")

#  Recursively process each person's folder in `acc`
for person_folder in os.listdir(acc_folder):
    person_path = os.path.join(acc_folder, person_folder)
    if os.path.isdir(person_path):
        process_person_folder(person_path)
