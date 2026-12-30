# Machine Watch · condition from sensor readings

A small dashboard that reads a machine's sensor values (air and process temperature, rotational speed, torque, tool wear) and says how likely it is to fail before it stops, with the probability in plain sight and the readings that moved it.

English by default, with an **EN / العربية** switch in the header. Arabic mirrors the whole page to right-to-left with the same content, not a stub.

## Run it

```bash
python -m pip install -r requirements.txt
python app.py
```

Then open `http://127.0.0.1:8000`. On Windows, double-click `run_windows.bat`.

The repo runs with no training step: `model.joblib` and `held_out_sample.csv` are included. Everything sits at the repo root, and the Tajawal family is embedded in `style.css` as base64 so the page works with no external files. To reproduce the numbers from scratch:

```bash
python download.py        # downloads the AI4I 2020 data from UCI if it is missing
python train.py           # prints the metrics, writes results.json and model.joblib
python -m unittest test_app
```

## The measured result

The data is 10,000 rows with 339 real failures (3.39%), split 75% train and 25% test, with 85 failures in the test half. The model is a HistGradientBoostingClassifier with 5-fold cross validation on the training part.

| Metric | Value |
| --- | --- |
| average precision on the test set | 0.873 |
| cross validation average precision | 0.859 ± 0.045 |
| ROC AUC | 0.982 |
| recall at 80% precision | 0.859 |
| confusion matrix at 0.5 | 2378 TN · 37 FP · 11 FN · 74 TP |

Out of 85 failures in the test set the model caught 74 and missed 11, and out of 2415 healthy rows it raised 37 false alarms. Its most important readings are rotational speed, the temperature difference between process and air, strain (wear × torque), power, and tool wear.

## Limits

- The data itself has quirks: most failures in it are tied to wear and speed, so the model is strong on that pattern and not guaranteed on machines that fail for other reasons.
- The data is not one machine followed over months, it is a collection of readings, so there is no time dimension: the model scores one moment and cannot say how many hours are left.
- 80% precision means one in five alarms is wrong, on purpose: a false alarm is cheaper than a missed failure.
- The numbers come from one split with a fixed seed (42). Other splits give average precision between 0.81 and 0.90 by cross validation.
- The dashboard shows stored rows from the test set, not a live connection to sensors.

## If someone asks you about it in an interview

**What is the problem?** A machine that fails without warning stops a whole production line. With sensor readings you can warn before it happens.

**What did you build?** A classifier trained on 10,000 readings, and a dashboard where you can watch the probability move as you move a slider.

**Why average precision and not accuracy?** Because failures are only 3.4%. A model that always says "healthy" scores 96.6% accuracy and is useless. Average precision measures how the model does on the rare case we care about catching.

**Which feature matters most?** Rotational speed and the temperature difference, then strain (wear × torque). Measured with permutation importance on the test set, not read off the model.

**How would you test it by hand?** Set tool wear to 240 minutes and leave the speed at 1500: the probability climbs to about 29.7% and it warns. Change the quality type to L, raise the speed to 2800 with a torque of 60: it reaches 99.96% and calls it at risk.

**What was hard?** Keeping the model sensitive to failures without flooding the screen with alarms. I used `class_weight="balanced"` and measured recall at 80% precision instead of taking 0.5 as the only threshold.

**What next?** Data with a time dimension (a timestamp per reading) so I can predict how many hours before the failure, not just whether it is likely.

## Sources

- Data: [AI4I 2020 Predictive Maintenance Dataset](https://archive.ics.uci.edu/dataset/601/ai4i+2020+predictive+maintenance+dataset), UCI Machine Learning Repository, CC BY 4.0.
- Font: Tajawal, SIL Open Font License, licence file in `OFL.txt`.
- All the code here is written from scratch.

---

**Mohamed Haytham · MH©2027**
