import pandas as pd
import os
import glob

# Base folder path
base_folder = r'D:\PROJECT\pred_data'
cgm_folder = os.path.join(base_folder, 'cgm')
event_folder = os.path.join(base_folder, 'events')

# Get list of all CGM files
cgm_files = glob.glob(os.path.join(cgm_folder, 'Dexcom_*.csv'))

for cgm_path in cgm_files:
    # Extract file number (e.g., XXX)
    file_id = os.path.basename(cgm_path).split('_')[-1].split('.')[0]

    # Build path to corresponding event file
    event_filename = f'Food_Log_{file_id}.csv'
    event_path = os.path.join(event_folder, event_filename)

    print(f"\nProcessing: Dexcom_{file_id}.csv & Food_Log_{file_id}.csv")

    # ===== Process CGM file =====
    try:
        df_cgm = pd.read_csv(cgm_path)
        df_cgm.rename(columns={
            'Timestamp (YYYY-MM-DDThh:mm:ss)': 'datetime',
            'Glucose Value (mg/dL)': 'glucose'
        }, inplace=True)

        df_cgm['datetime'] = pd.to_datetime(df_cgm['datetime'], errors='coerce')
        df_cgm = df_cgm[df_cgm['datetime'].notna()]
        df_cgm = df_cgm[['datetime', 'glucose']]

        df_cgm['datetime'] = df_cgm['datetime'].dt.round('5min')
        df_cgm = df_cgm.drop_duplicates(subset='datetime')

        df_cgm.set_index('datetime', inplace=True)
        full_range = pd.date_range(start=df_cgm.index.min(), end=df_cgm.index.max(), freq='5min')
        df_cgm_full = df_cgm.reindex(full_range)
        df_cgm_full.index.name = 'datetime'

        missing_before = df_cgm_full['glucose'].isna().sum()
        df_cgm_full['glucose'] = df_cgm_full['glucose'].interpolate(method='linear')
        missing_after = df_cgm_full['glucose'].isna().sum()

        print(f"  CGM - Missing before: {missing_before}, after: {missing_after}")

        # Save cleaned CGM
        df_cgm_full.to_csv(cgm_path)

    except Exception as e:
        print(f"  Error processing CGM file: {e}")

    # ===== Process Event file =====
    if os.path.exists(event_path):
        try:
            df_event = pd.read_csv(event_path)
            df_event.rename(columns={'time_begin': 'meal'}, inplace=True)
            df_event = df_event[['date', 'meal']]
            df_event.to_csv(event_path, index=False)
            print(f"  Event log cleaned.")
        except Exception as e:
            print(f"  Error processing event file: {e}")
    else:
        print(f"  Event file {event_filename} not found.")
