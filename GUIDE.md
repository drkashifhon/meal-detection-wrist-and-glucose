# Follow the project

[Overview](README.md) · [Original results](results/) · [CAD](cad/) · [Prediabetes](prediabetes/) · [HPC jobs](hpc/)

## Check the result with Python

Start Python 3 in the repository root, next to `README.md`. This read-only example was added to the guide. It reads the two original CAD tables using the standard library. It requires no sensor files, machine learning packages or GPU.

```python
import csv
from pathlib import Path

for threshold, filename in [
    ("0.20", "cad_daily_threshold_020.csv"),
    ("0.25", "cad_daily_threshold_025.csv"),
]:
    with (Path("results/cad") / filename).open(newline="") as file:
        rows = list(csv.DictReader(file))
    best = max(rows, key=lambda row: float(row["F1 Score"]))
    print(threshold, best["Model"], round(float(best["F1 Score"]), 3),
          round(float(best["FP/TP"]), 3))
```

The columns are threshold, model, time-point F1 and false detections per overlapping detection.

```text
0.20 LSTM_256_long 0.375 0.906
0.25 LSTM_256_long 0.358 0.732
```

The check selects the highest F1 from each of the two 11-row CSVs. It verifies the README ranking without recomputing predictions.

### Redraw the original heatmap

The [original scorer](cad/evaluation/cad_evaluate_daily.py) draws a heatmap after reading private predictions. To draw it directly from the saved 0.20 table, install the plotting packages in a Python environment.

```bash
python -m pip install pandas matplotlib seaborn
```

Run the following in Python from the repository root. The plotting commands follow the original script. Fonts and spacing may vary by environment.

```python
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

results_df = pd.read_csv("results/cad/cad_daily_threshold_020.csv")
plt.figure(figsize=(10, 6))
sns.heatmap(results_df.set_index("Model"), annot=True, cmap="YlGnBu", fmt=".2f")
plt.title("Evaluation Metrics (Threshold = 0.20)")
plt.tight_layout()
plt.show()
```

[Compare the saved image](figures/cad_daily_threshold_020.png). The `F1 Score` column is time-point F1. The original `Episode_TPR` mixes missed days with detected episodes. For example, detecting breakfast could hide a missed lunch and dinner.

## Choose a classifier

Each Slurm job uses its Python script's name with a `.slurm` extension. The two wrist classifiers share a network architecture. Their input filters differ.

| Experiment | Python entry point | Input | Slurm |
|---|---|---|---|
| CAD windows | [`cad_window_classifier.py`](cad/models/cad_window_classifier.py) | Six motion channels at 15 Hz | [Job](hpc/cad/cad_window_classifier.slurm) |
| CAD daily context | [`cad_daily_classifier.py`](cad/models/cad_daily_classifier.py) | Every seventh window probability | [Job](hpc/cad/cad_daily_classifier.slurm) |
| Prediabetes wrist | [`prediabetes_wrist_classifier.py`](prediabetes/wrist/prediabetes_wrist_classifier.py) | Three acceleration channels at 32 Hz | [Job](hpc/prediabetes/prediabetes_wrist_classifier.slurm) |
| Prediabetes wrist with magnitude filtering | [`prediabetes_wrist_classifier_magnitude.py`](prediabetes/wrist/prediabetes_wrist_classifier_magnitude.py) | Same channels with a magnitude filter | [Job](hpc/prediabetes/prediabetes_wrist_classifier_magnitude.slurm) |
| Prediabetes glucose | [`prediabetes_cgm_classifier.py`](prediabetes/glucose/prediabetes_cgm_classifier.py) | Three consecutive glucose readings | [Job](hpc/prediabetes/prediabetes_cgm_classifier.slurm) |

## Trace the original CAD implementation

The steps below describe the original scripts for readers with authorized data. Many run on import, read from the current working directory and overwrite existing outputs. Use a separate working directory and copies of inputs. Keep the four published CSVs as reference copies.

### 1. Prepare and pair the recordings

1. [Extract the sensor channels](cad/preprocessing/cad_01_extract_channels.py). The script processes sensor CSVs. Supply the annotation text files separately.
2. [Build the clock](cad/preprocessing/cad_02_align_timestamps.py) from the event file's `START` time at 15 Hz. The script pairs `gen data/CSV/<person>/` with `gen data/events/<person>/`. Check that the first row after the CSV header contains units, since the script skips it.
3. [Convert text annotations to meal intervals](cad/preprocessing/cad_03_parse_meals.py). When setting Windows paths, use forward slashes or raw strings to avoid escape warnings.
4. Place the resulting files under the training script's base folder as shown below. [Check the pairs](cad/preprocessing/cad_04_check_pairs.py), then [merge annotations](cad/preprocessing/cad_05_merge_events.py) for evaluation.

| Folder under the CNN base directory | Source | Required columns |
|---|---|---|
| `acc/` | Step 2, `processed_data/` | `timestamp, acc_x, acc_y, acc_z, gyr_x, gyr_y, gyr_z` |
| `events/` | Step 3, `proevents/` | `Date, Start_Time, End_Time` |

Both filenames need the same participant key, a capital P followed by digits. The loader keeps one file per key in each folder, so a second file with that key replaces the first in memory.

### 2. Train the window classifier

The [window CNN](cad/models/cad_window_classifier.py) uses 5,400 samples per channel, five participant folds and balanced training windows. The design follows [Sharma and Hoover's large-window CNN](https://doi.org/10.3390/bioengineering9020070).

Its output, `cadtrainfold_local_probabilities_v2.csv`, contains `Participant, Date, Start Time, Label, P(E_w)`. The last column is the CNN probability. Both paths below begin with this file.

### 3A. Detect episodes directly

The [threshold detector](cad/evaluation/cad_detect_episodes.py) uses 0.90 to start and 0.50 to continue. It merges gaps up to 30 seconds, retains episodes lasting one to 45 minutes and writes `detected_episodes.csv`. The [direct evaluator](cad/evaluation/cad_evaluate_episodes.py) reads that output and `combined_events.csv`.

### 3B. Use the daily sequence

The [daily classifier](cad/models/cad_daily_classifier.py) reads the CNN file from a configured path. It samples every seventh score, standardizes the sequence and fits bidirectional recurrent models. It writes one `predictions_*_long.csv` per model with `Participant, Date, Timestamp, RNN, Units, PEd`. The saved comparisons cover five GRU and six LSTM sizes.

The [daily evaluator](cad/evaluation/cad_evaluate_daily.py) reads every matching prediction file in its working directory and `combined_events.csv`. Use a clean folder per run. The original backup calls the reference file `cadcombined_events.csv`.

- **Time points.** The scorer checks whether a window start falls inside a meal. The CNN training label instead requires more than half the window to overlap a single meal.
- **Episodes.** A positive run ends six minutes after its last positive timestamp. Each detection overlapping any meal by at least one second counts as a hit. Repeated matches are possible.
- **Thresholds.** The daily evaluator sets 0.20 despite a comment referring to 0.25. Its printed filename also differs from the name it writes. For a separate 0.25 run, update the output filename and plot title as well as the threshold in a working copy.

## Follow the prediabetes experiments

### Wrist acceleration

The [three-axis CNN](prediabetes/wrist/prediabetes_wrist_classifier.py) and [magnitude-filter variant](prediabetes/wrist/prediabetes_wrist_classifier_magnitude.py) match the first digits in each filename. The `acc/` files need `datetime, x, y, z`. The `events/` files need `date, Start_Time, End_Time`.

Both variants remove missing and all-zero samples, smooth the signal and normalize by day. The second keeps standardized acceleration vectors with magnitude strictly between 0.1 and 5.0 and writes `nanmagnitudelocal_probabilities.csv`.

The [wrist sweep](prediabetes/wrist/prediabetes_wrist_evaluate.py) takes `nanlocal_probabilities.csv` and the separate reference `predcombined_events.csv` to produce the [21-row table](results/prediabetes/prediabetes_wrist_threshold_sweep.csv). The first CNN script writes `local_probabilities.csv`. The archive does not show how that filename changed.

### Continuous glucose monitoring

**Work on disposable copies.** [The preprocessing script](prediabetes/glucose/prediabetes_cgm_preprocess.py) rewrites both `cgm/Dexcom_*.csv` and `events/Food_Log_*.csv` in place. It regularizes the glucose time grid and interpolates missing values.

The [glucose CNN](prediabetes/glucose/prediabetes_cgm_classifier.py) reads cleaned glucose (`datetime, glucose`) and meal logs (`date, meal`) and writes `CGM_local_probabilities.csv`. The [glucose sweep](prediabetes/glucose/prediabetes_cgm_evaluate.py) also needs `final_cleaned_gt_meal_windows.csv` to produce the [40-row table](results/prediabetes/prediabetes_cgm_threshold_sweep.csv).

The [alternate labeling experiment](prediabetes/glucose/prediabetes_cgm_label_windows.py) reads merged files and writes `labeled_cgm_windows.csv`. The CNN generates its own labels independently.

Both sweep tables use `TS` to open an episode and `TE` to keep it open. Their original recall and F1 columns share the missed-day limitation described above. Some glucose references also had missing start or end times.

## Match the saved results to the original outputs

The repository names identify the dataset and experiment. The scripts still use their original CSV names in private working directories. The two CAD results use matching names in [figures](figures/) and [results](results/cad/).

| Original CSV | Included result |
|---|---|
| `combined_evaluation_metrics20.csv` | [`cad_daily_threshold_020.csv`](results/cad/cad_daily_threshold_020.csv) |
| `combined_evaluation_metrics.csv` | [`cad_daily_threshold_025.csv`](results/cad/cad_daily_threshold_025.csv) |
| `threshold_sweep_results.csv` | [`prediabetes_wrist_threshold_sweep.csv`](results/prediabetes/prediabetes_wrist_threshold_sweep.csv) |
| `predthreshold_sweep_results.csv` | [`prediabetes_cgm_threshold_sweep.csv`](results/prediabetes/prediabetes_cgm_threshold_sweep.csv) |

## Environment and cluster settings

- Replace `D:\PROJECT`, `/path/to/project` and the placeholder subject lists with settings for your authorized files. Raw data, participant predictions and trained weights are excluded.
- Training and processing scripts import TensorFlow/Keras, NumPy, pandas, SciPy, scikit-learn, Matplotlib, seaborn and wrapt. The original package versions are unknown.
- The [Slurm jobs](hpc/) retain the original cluster, partition, task counts, GPU and time requests. Adjust these for your site. The launchers use the Python environment active at submission and leave shell profiles alone. Set any required account or notification options through Slurm.
- Submit from the repository root. The job finds its script relative to `SLURM_SUBMIT_DIR`, then runs in `VSC_DATA`. Choose an existing private directory for relative inputs and outputs. Update any absolute input paths in your working copy separately. The CGM classifier writes to its configured base directory.

For example, after configuring the paths and activating your environment, you can submit the [CAD window job](hpc/cad/cad_window_classifier.slurm) as follows.

```bash
export VSC_DATA=/path/to/private/run
sbatch hpc/cad/cad_window_classifier.slurm
```

The [event merge job](hpc/cad/cad_05_merge_events.slurm) is separate. The daily model requires the window probabilities, so wait for the window job to finish and check its output path before submitting the daily job.
