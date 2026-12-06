"""Time-clustered sensitivity analysis for the HOT3D landmark pilot.

python bootstrap_landmarks.py results/landmark_errors.csv results
"""

import argparse
import csv
import math
from pathlib import Path

import numpy as np

LANDMARKS = ("wrist", "thumb_tip", "index_tip", "middle_tip", "ring_tip", "little_tip")
METRICS = ("six_landmark_mean",) + LANDMARKS
CONDITIONS = ("unaltered", "palm_mask", "background_mask")
CONTRASTS = ((1, 0), (2, 0), (1, 2))
REPLICATES = 20000
SEED = 20261206


def read_measurements(file):
    with file.open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    times = sorted({int(row["time_ns"]) for row in rows})
    crops = sorted({(int(row["hand"]), row["stream"]) for row in rows})
    if len(times) != 15 or len(crops) != 4:
        raise ValueError("Expected two hands in two streams at fifteen times")
    measured = np.full((len(times), len(crops), len(CONDITIONS), len(LANDMARKS)), np.nan)
    for row in rows:
        index = (times.index(int(row["time_ns"])),
                 crops.index((int(row["hand"]), row["stream"])),
                 CONDITIONS.index(row["condition"]), LANDMARKS.index(row["landmark"]))
        if np.isfinite(measured[index]):
            raise ValueError("Duplicate crop, condition and landmark")
        measured[index] = float(row["error_crop_px"])
    if not np.isfinite(measured).all():
        raise ValueError("Incomplete paired data")
    values = np.concatenate((measured.mean(axis=-1, keepdims=True), measured), axis=-1)
    return times, crops, values


def paired_interval(values, block_length):
    """Each sampled time carries its two hands, both views and all mask conditions."""
    rng = np.random.default_rng(SEED + block_length)
    n_times, _, n_conditions, n_metrics = values.shape
    deltas = np.empty((REPLICATES, len(CONTRASTS), n_metrics))
    for start in range(0, REPLICATES, 400):
        batch = min(400, REPLICATES - start)
        block_starts = rng.integers(n_times, size=(batch, math.ceil(n_times / block_length)))
        sampled = (block_starts[:, :, None] + np.arange(block_length)) % n_times
        times = sampled.reshape(batch, -1)[:, :n_times]
        resampled = values[times].reshape(batch, -1, n_conditions, n_metrics)
        medians = np.median(resampled, axis=1)
        for index, (masked, reference) in enumerate(CONTRASTS):
            deltas[start:start+batch, index] = medians[:, masked] - medians[:, reference]
    return np.quantile(deltas, [0.025, 0.975], axis=0)


def write_csv(file, rows):
    with file.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("landmark_errors", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    times, crops, values = read_measurements(args.landmark_errors)
    medians = np.median(values, axis=(0, 1))
    intervals = {length: paired_interval(values, length) for length in (1, 3, 5)}
    rows = []
    for i, metric in enumerate(METRICS):
        for k, (masked, reference) in enumerate(CONTRASTS):
            row = dict(metric=metric, condition=CONDITIONS[masked], reference=CONDITIONS[reference],
                       median_condition_px=medians[masked, i], median_reference_px=medians[reference, i],
                       difference_px=medians[masked, i]-medians[reference, i])
            for length, bounds in intervals.items():
                row[f"lower95_block{length}_px"] = bounds[0, k, i]
                row[f"upper95_block{length}_px"] = bounds[1, k, i]
            rows.append(row)
    args.output.mkdir(parents=True, exist_ok=True)
    write_csv(args.output/"bootstrap_summary.csv", rows)
    hands = []
    for hand in sorted({h for h, _ in crops}):
        selected = [index for index, (h, _) in enumerate(crops) if h == hand]
        for stream in ["both"] + sorted({s for _, s in crops}):
            cols = [index for index in selected if stream == "both" or crops[index][1] == stream]
            scores = np.median(values[:, cols], axis=(0, 1))
            for i, metric in enumerate(METRICS):
                hands.append(dict(hand=hand, stream=stream, metric=metric, original_px=scores[0, i],
                                  palm_px=scores[1, i], corner_px=scores[2, i],
                                  palm_minus_original_px=scores[1, i]-scores[0, i]))
    write_csv(args.output/"hand_view_summary.csv", hands)
    print(f"{len(times)} instants spanning {(times[-1]-times[0])/1e9:.3f} seconds")
    print("Palm minus original, crop pixels. Intervals for time blocks of 1, 3 and 5.")
    for row in rows:
        if row["condition"] == "palm_mask" and row["reference"] == "unaltered":
            bounds = []
            for length in intervals:
                low = row[f"lower95_block{length}_px"]
                high = row[f"upper95_block{length}_px"]
                bounds.append(f"[{low:.3f}, {high:.3f}]")
            print(row["metric"], f"{row['difference_px']:.3f}",
                  *bounds)


if __name__ == "__main__":
    main()
