# Meal detection from wrist motion and glucose

**Can the pattern of movement across a day help a wrist sensor recognize a meal?** During my visit to KU Leuven, I implemented the two-stage method from [Tang et al., *Detecting Eating Episodes From Wrist Motion Using Daily Pattern Analysis*](https://doi.org/10.1109/JBHI.2023.3341077) on the [Clemson All-Day dataset (CAD)](https://cecas.clemson.edu/ahoover/allday/). I then explored wrist acceleration and continuous glucose monitoring (CGM) in a prediabetes dataset.

[Verify the results with Python](GUIDE.md) · [Browse the CSVs](results/) · [See the figures](figures/) · [Inspect the Slurm jobs](hpc/)

The [CAD implementation](cad/) uses six wrist channels and a daily sequence model. The [prediabetes experiments](prediabetes/) use separate wrist and glucose classifiers. The filenames start with `cad_`, `prediabetes_wrist_` or `prediabetes_cgm_` so each experiment is easy to identify outside its folder.

## CAD · From wrist motion to meal detection

I used the KU Leuven cluster to train a convolutional neural network (CNN) on short windows of wrist motion. I then tried two ways to turn the same CNN scores into meal detections.

| Stage | What the code does |
|---|---|
| 1 · [Prepare the recordings](cad/preprocessing/) | Align three accelerometer and three gyroscope channels at 15 Hz with the start and end of each logged meal. |
| 2 · [Score windows](cad/models/cad_window_classifier.py) | Slide a six-minute window forward every 15 seconds. A training window is positive if one meal covers more than half of it. |
| 3A · [Detect meals directly](cad/evaluation/cad_detect_episodes.py) | Start a detection when the CNN score reaches 0.90, keep it open at 0.50 or higher, then merge nearby detections. |
| 3B · [Use the whole day](cad/models/cad_daily_classifier.py) | Feed every seventh CNN score to a bidirectional GRU or LSTM. Each step represents 105 seconds. This model uses later observations, so it works offline. |
| 4 · [Compare daily models](cad/evaluation/cad_evaluate_daily.py) | Evaluate 11 saved configurations at two thresholds. The results below come from path 3B. |

## CAD · Comparing decision thresholds

The **256-unit bidirectional LSTM** had the highest time-point F1 at both thresholds. At 0.25, it produced fewer false detections per hit but missed more eating time.

| Threshold | Time precision | Time recall | Time F1 | Balanced accuracy | FP/TP |
|---|---:|---:|---:|---:|---:|
| [0.20](results/cad/cad_daily_threshold_020.csv) | 35.0% | 40.4% | **0.375** | 68.0% | 0.906 |
| [0.25](results/cad/cad_daily_threshold_025.csv) | 39.6% | 32.6% | 0.358 | 64.8% | **0.732** |

Time-point F1 measures how well the model classified sampled timestamps as eating or non-eating. **FP/TP** is the number of false detections per detection that overlapped a logged meal by at least one second.

**How to read the original heatmap.** The scorer counted missed days and could give several detections credit for the same meal. Its `Episode_TPR` column is unreliable as meal-level recall. The training script also used the test fold for early stopping, so these numbers describe the saved runs. Performance on new participants remains unverified.

![Original heatmap for 11 daily models at threshold 0.20. The final column shows FP/TP.](figures/cad_daily_threshold_020.png)

[Heatmap at 0.25](figures/cad_daily_threshold_025.png) · [Earlier threshold comparison](figures/cad_episode_thresholds.png) · [Without a maximum duration](figures/cad_episode_thresholds_no_duration_cap.png)

## Prediabetes · Wrist and glucose experiments

I used the [BIG IDEAs Lab wearable dataset](https://physionet.org/content/big-ideas-glycemic-wearable/1.1.2/) to explore two different signals.

- **Wrist acceleration** — I adapted the [wrist CNN](prediabetes/wrist/prediabetes_wrist_classifier.py) to three axes at 32 Hz. A [second version](prediabetes/wrist/prediabetes_wrist_classifier_magnitude.py) added a filter on the magnitude of the motion signal. In the saved wrist evaluation, 12 of 150 detections overlapped a logged meal at start and end thresholds of 0.60 and 0.30. [View all 21 threshold pairs](results/prediabetes/prediabetes_wrist_threshold_sweep.csv).
- **Glucose** — I trained a [separate CNN](prediabetes/glucose/prediabetes_cgm_classifier.py) on three glucose readings spaced five minutes apart. Its target extended from five minutes before a food log to one hour afterward. [View all 40 threshold pairs](results/prediabetes/prediabetes_cgm_threshold_sweep.csv).

The two experiments used different targets. Their episode scores share the counting limitation above, and some glucose logs lacked valid boundaries. The results do not establish that the full CAD model transfers to this population.

## Using the repository

The [file guide](GUIDE.md) shows how to verify the table, redraw the heatmap and trace each script to its inputs and outputs. I organized the original scripts by dataset, replaced private identifiers and paths with placeholders, and updated the Slurm launchers to use the new filenames. The model and evaluation logic, four aggregate tables and four figures are unchanged.

Full training requires separate participant data and local configuration. **Use copies of input data. The glucose preprocessing script overwrites both glucose and food-log files.**


## License

The source code in this repository is licensed under the
[MIT License](LICENSE).

The original research papers and third-party datasets remain
subject to their respective copyrights, licenses and terms of use.
