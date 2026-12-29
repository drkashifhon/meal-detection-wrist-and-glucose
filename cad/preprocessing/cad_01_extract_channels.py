import os
import pandas as pd

# ✅ Correct file paths
base_folder = r"D:\PROJECT\cad dataset\raw data"
output_folder = r"D:\PROJECT\cad dataset\gen data"

# ✅ Ensure the output folder exists
os.makedirs(output_folder, exist_ok=True)

# ✅ Normalize column matching
timestamp_keywords = ["timestamp", "time", "msec", "msecs"]
accel_keywords = ["accel", "acceleration"]
gyro_keywords = ["gyro", "gyroscope"]

# ✅ Function to rename columns
def rename_columns(df, timestamp_col, accel_cols, gyro_cols):
    column_rename_dict = {}

    # ✅ Rename timestamp column
    if timestamp_col:
        column_rename_dict[timestamp_col] = "timestamp"

    # ✅ Rename accelerometer columns
    for i, col in enumerate(accel_cols):
        column_rename_dict[col] = f"acc_{['x', 'y', 'z'][i]}" if i < 3 else f"acc_{i+1}"

    # ✅ Rename gyroscope columns
    for i, col in enumerate(gyro_cols):
        column_rename_dict[col] = f"gyr_{['x', 'y', 'z'][i]}" if i < 3 else f"gyr_{i+1}"

    # ✅ Apply renaming
    df.rename(columns=column_rename_dict, inplace=True)

    print("Renamed Columns:", column_rename_dict)
    return df

# ✅ Function to detect relevant columns
def find_columns(column_names):
    column_names = [col.lower().strip() for col in column_names]  # Normalize names

    timestamp_col = next((col for col in column_names if any(kw in col for kw in timestamp_keywords)), None)
    accel_cols = [col for col in column_names if any(kw in col for kw in accel_keywords)]
    gyro_cols = [col for col in column_names if any(kw in col for kw in gyro_keywords)]

    print("Found Timestamp:", timestamp_col)
    print("Found Accelerometer Columns:", accel_cols)
    print("Found Gyroscope Columns:", gyro_cols)

    return timestamp_col, accel_cols, gyro_cols

# ✅ Recursively find and process CSV files
for root, dirs, files in os.walk(base_folder):
    for file in files:
        if file.endswith(".csv"):  # Process only CSV files
            file_path = os.path.join(root, file)  # Get full file path
            
            try:
                print(f"\nProcessing file: {file_path}")  # Debugging

                #  Read CSV, skip "sep=" row, and handle encoding issues
                df = pd.read_csv(file_path, sep='\t', encoding='utf-8', skiprows=1, low_memory=False)

                #  Print detected column names
                print("Detected columns:", df.columns.tolist())

                #  Normalize column names
                df.columns = df.columns.str.strip().str.lower()

                #  Identify relevant columns
                timestamp_col, accel_cols, gyro_cols = find_columns(df.columns)

                if timestamp_col and accel_cols and gyro_cols:
                    #  Extract relevant columns
                    selected_columns = [timestamp_col] + accel_cols + gyro_cols
                    extracted_data = df[selected_columns].dropna(how="all")  # Remove empty rows

                    #  Rename columns
                    extracted_data = rename_columns(extracted_data, timestamp_col, accel_cols, gyro_cols)

                    #  Convert `msecs` to datetime with error handling
                    extracted_data["timestamp"] = pd.to_numeric(extracted_data["timestamp"], errors="coerce")  # Ensure numeric
                    extracted_data["timestamp"] = extracted_data["timestamp"].astype("float64")  # Convert to float

                    #  **Check if timestamps are in seconds instead of milliseconds**
                   # if extracted_data["timestamp"].max() < 1e10:  # If max timestamp is less than 10-digit, it's in seconds
                   #     extracted_data["timestamp"] = extracted_data["timestamp"] * 1000  # Convert to milliseconds

                    #  Preserve subfolder structure in output
                    relative_path = os.path.relpath(root, base_folder)
                    save_dir = os.path.join(output_folder, relative_path)
                    os.makedirs(save_dir, exist_ok=True)

                    #  Save extracted data
                    output_file_path = os.path.join(save_dir, file)
                    extracted_data.to_csv(output_file_path, index=False)

                    print(f"Processed: {file} → Saved in {save_dir}")

                else:
                    print(f"Skipping {file} (Required columns not found)")

            except Exception as e:
                print(f"Error processing {file}: {e}")
