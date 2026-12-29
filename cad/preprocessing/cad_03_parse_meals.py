# -*- coding: utf-8 -*-
"""
Created on Wed Mar 19 13:14:02 2025
text to csv conversion of events
@author: kashi
"""

import os
import pandas as pd
from datetime import datetime

# ✅ Define Input & Output Folders
input_folder = "D:\PROJECT\cad dataset\gen data\events" # Change this to your actual folder path
output_folder = "D:\PROJECT\cad dataset\gen data\proevents"  # Change this to where CSV files should be saved

# ✅ Ensure output folder exists
os.makedirs(output_folder, exist_ok=True)

# ✅ Function to Parse Meal Data from Text Files
def parse_meal_file(file_path):
    with open(file_path, "r", encoding="utf-8") as file:
        lines = file.readlines()

    meals = []
    start_date = None  # Store the extracted start date

    for line in lines:
        parts = line.strip().split()

        if parts[0] == "START":
            start_date = parts[1]  # Extract date from START line
            continue

        if parts[0] == "END":
            break  # Stop processing at END

        if len(parts) >= 7:  # Ensure the line contains a meal entry
            meal_name = parts[0]
            start_time = parts[1]
            end_time = parts[2]
            food_items = " ".join(parts[6:])  # Extract food items

            # Convert time strings to datetime objects
            start_dt = datetime.strptime(f"{start_date} {start_time}", "%Y-%m-%d %H:%M:%S")
            end_dt = datetime.strptime(f"{start_date} {end_time}", "%Y-%m-%d %H:%M:%S")

            # Calculate duration
            duration = str(end_dt - start_dt)

            # Store meal data
            meals.append([start_date, meal_name, start_time, end_time, duration, food_items])

    # Convert to DataFrame
    df = pd.DataFrame(meals, columns=["Date", "Meal #", "Start_Time", "End_Time", "Duration", "Food_Items"])
    return df

# ✅ Recursively Process All .txt Files in Folder
for root, _, files in os.walk(input_folder):
    for file in files:
        if file.endswith(".txt"):
            txt_file_path = os.path.join(root, file)
            print(f"Processing: {txt_file_path}")

            # Parse text file and convert to DataFrame
            df_meals = parse_meal_file(txt_file_path)

            if not df_meals.empty:
                # ✅ Maintain Folder Structure in Output
                relative_path = os.path.relpath(root, input_folder)  # Get relative subfolder path
                save_dir = os.path.join(output_folder, relative_path)
                os.makedirs(save_dir, exist_ok=True)  # Ensure subfolder exists

                # ✅ Save CSV file with same name as .txt file
                csv_file_path = os.path.join(save_dir, file.replace(".txt", ".csv"))
                df_meals.to_csv(csv_file_path, index=False)

                print(f"✅ Saved CSV: {csv_file_path}")
            else:
                print(f"⚠ No meal data found in {txt_file_path}")

print("🎯 Conversion Completed!")
