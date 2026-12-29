import pandas as pd
import os
import re

def extract_participant_id(filename):
    """Extracts participant ID like 'PXXXX' from filename."""
    match = re.search(r'P\d+', filename)
    return match.group() if match else None

def merge_event_files_to_csv(events_folder, output_file="combined_events.csv"):
    all_events = []

    for root, _, files in os.walk(events_folder):
        for filename in files:
            if filename.endswith(".csv"):
                filepath = os.path.join(root, filename)
                try:
                    df = pd.read_csv(filepath)
                    participant_id = extract_participant_id(filename)
                    df["Participant"] = participant_id
                    # Move Participant to first column
                    cols = ['Participant'] + [col for col in df.columns if col != 'Participant']
                    df = df[cols]
                    all_events.append(df)
                except Exception as e:
                    print(f"⚠️ Could not read {filename}: {e}")

    if all_events:
        events_df = pd.concat(all_events, ignore_index=True)
        events_df.to_csv(output_file, index=False)
        print(f"✅ Merged {len(all_events)} event files into {output_file}")
    else:
        print("❌ No event files found or merged.")

# Example usage
merge_event_files_to_csv(r"/path/to/project/cgm_project/raw_data/processed_cad_data/events")
