# Apple Health metric notes

This project reads daily averages from the Shortcuts text exports. The metric
keys are `ls` (resting heart rate, beats per minute), `hrv` (heart rate
variability, milliseconds), `rl` (wrist temperature, degrees Celsius), `ht`
(respiratory rate, breaths per minute), and `spo` (blood oxygen saturation,
percent). Data is grouped by calendar day before analysis.

The cardio command compares the selected recent window with baselines. Some
baselines are configured manually in `health.py`; others are calculated from
older available observations. A flagged value means only that a configured
threshold was crossed. It is not a diagnosis and the thresholds are not medical
decision rules.

The deterministic report is calculated by Python and stored measurements are
read from a local SQLite database. The language model may summarize these
results, but it must not replace the computed values or invent missing data.
