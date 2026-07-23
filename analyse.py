#!/usr/bin/env python3

"""
analyse.py

Identifies and classifies events in multi-hour environmental audio recordings.

Usage

    python analyse.py recording.wav [outdir]

Produces

    outdir/
        events.csv
        summary.csv
        suspicious_events.csv
        confidence_histogram.png
        timeline.png
"""

from pathlib import Path
import argparse
import math

import librosa
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
import numpy as np
import pandas as pd
import tensorflow_hub as hub
from tqdm import tqdm

###############################################################################
# Configuration
###############################################################################

MODEL = "https://tfhub.dev/google/yamnet/1"

CLASS_MAP = "yamnet_class_map.csv"

MERGE_GAP = 1.0

# Palette endpoints
LOW_CONF_COL = "#eeeeee"      # confidence = 0
HIGH_CONF_COL = "#0057ff"     # confidence = 1

###############################################################################
# Utility
###############################################################################


def entropy(prob):
    p = prob + 1e-12
    return -(p * np.log(p)).sum()

cmap = LinearSegmentedColormap.from_list(
    "confidence",
    [LOW_CONF_COL, HIGH_CONF_COL]
)

# conf in [0, 1], returns RGBA tuple
def confidence_colour(conf):
    return cmap(conf)


###############################################################################
# Main
###############################################################################


def analyse(filename, outdir):

    print("Loading YAMNet...")
    model = hub.load(MODEL)

    print("Loading labels...")
    labels = pd.read_csv(CLASS_MAP)["display_name"].tolist()

    print("Loading audio...")
    audio, sr = librosa.load(filename, sr=16000, mono=True)

    duration = len(audio) / sr

    print(f"Duration : {duration/3600:.2f} hours")

    print("Running inference in chunks...")

    chunk_seconds = 300       # 5 minutes
    overlap_seconds = 5       # 5 seconds overlap
    frame_step = 0.48         # YAMNet frame hop: 0.48s (for a 0.96s audio window)

    chunk_samples = chunk_seconds * sr
    overlap_samples = overlap_seconds * sr
    step_samples = chunk_samples - overlap_samples

    all_scores = []

    for start in tqdm(
        range(0, len(audio), step_samples)
    ):

        chunk = audio[start:start + chunk_samples]

        scores, embeddings, spectrogram = model(chunk)

        scores = scores.numpy()

        # Remove frames belonging to the overlap with the previous chunk.
        if start > 0:
            overlap_frames = round(overlap_seconds / frame_step)
            scores = scores[overlap_frames:]

        all_scores.append(scores)

    scores = np.vstack(all_scores)

    frame_count = scores.shape[0]

    print(f"{frame_count:,} frames")

    rows = []

    for i in range(frame_count):

        p = scores[i]

        order = np.argsort(p)[::-1]

        top = order[0]
        second = order[1]

        conf = float(p[top])
        conf2 = float(p[second])

        margin = conf - conf2

        ent = entropy(p)

        rows.append(
            {
                "time": i * frame_step,
                "class": labels[top],
                "confidence": conf,
                "second": labels[second],
                "second_confidence": conf2,
                "margin": margin,
                "entropy": ent,
            }
        )

    frames = pd.DataFrame(rows)

    max_entropy = math.log(len(labels))

    frames["unknown_score"] = (
        (1 - frames.confidence)
        + (frames.entropy / max_entropy)
        + (1 - frames.margin)
    ) / 3

    ###########################################################################
    # Merge adjacent frames
    ###########################################################################

    events = []

    current = None

    for row in frames.itertuples():

        if current is None:

            current = dict(
                start=row.time,
                end=row.time + frame_step,
                cls=row._2,
                confidence=[row.confidence],
                entropy=[row.entropy],
                margin=[row.margin],
                unknown=[row.unknown_score],
            )

            continue

        same_class = row._2 == current["cls"]

        close = row.time - current["end"] < MERGE_GAP

        if same_class and close:

            current["end"] = row.time + frame_step
            current["confidence"].append(row.confidence)
            current["entropy"].append(row.entropy)
            current["margin"].append(row.margin)
            current["unknown"].append(row.unknown_score)

        else:

            events.append(current)

            current = dict(
                start=row.time,
                end=row.time + frame_step,
                cls=row._2,
                confidence=[row.confidence],
                entropy=[row.entropy],
                margin=[row.margin],
                unknown=[row.unknown_score],
            )

    if current:
        events.append(current)

    event_rows = []

    for e in events:

        event_rows.append(
            {
                "start": e["start"],
                "end": e["end"],
                "duration": e["end"] - e["start"],
                "class": e["cls"],
                "confidence": np.mean(e["confidence"]),
                "entropy": np.mean(e["entropy"]),
                "margin": np.mean(e["margin"]),
                "unknown_score": np.mean(e["unknown"]),
            }
        )

    events = pd.DataFrame(event_rows)

    ###########################################################################
    # Summary
    ###########################################################################

    summary = (
        events.groupby("class")
        .agg(
            count=("class", "count"),
            total_duration=("duration", "sum"),
            mean_confidence=("confidence", "mean"),
        )
        .sort_values("total_duration", ascending=False)
    )

    ###########################################################################
    # Output CSV
    ###########################################################################

    events.to_csv(outdir / "events.csv", index=False)

    summary.to_csv(outdir / "summary.csv")

    events.sort_values(
        "unknown_score",
        ascending=False
    ).head(200).to_csv(
        outdir / "suspicious_events.csv",
        index=False,
    )

    ###########################################################################
    # Confidence histogram
    ###########################################################################

    plt.figure(figsize=(8, 4))
    plt.hist(events.confidence, bins=30)
    plt.xlabel("Confidence")
    plt.ylabel("Events")
    plt.tight_layout()
    plt.savefig(outdir / "confidence_histogram.png")
    plt.close()

    ###########################################################################
    # Timeline
    ###########################################################################

    # sorted by total duration:
    # classes = summary.index.tolist()

    # sorted by first occurrence:
    classes = (
      events.groupby("class")
      .start.min()
      .sort_values(ascending=True)
    ).index.tolist()

    ypos = {c: i for i, c in enumerate(classes)}

    plt.figure(figsize=(16, max(6, len(classes) * 0.3)))

    for e in events.itertuples():

        y = ypos[e._4]

        plt.plot(
            [(e.start / 60 - 2.5) / 60, (e.end / 60 + 2.5) / 60],
            [y, y],
            linewidth=5,
            color=confidence_colour(e.confidence),
            solid_capstyle="round",
        )

    plt.yticks(range(len(classes)), classes)

    plt.xlabel("Hours")

    plt.tight_layout()

    plt.savefig(outdir / "timeline.png")

    plt.close()

    ###########################################################################

    print()

    print("Summary")

    print(summary.head(20))

    print()

    print(f"Events : {len(events):,}")

    print(f"Classes: {len(summary)}")

    print()

    print("Done.")


###############################################################################


if __name__ == "__main__":

    parser = argparse.ArgumentParser()

    parser.add_argument("audio")
    parser.add_argument("outdir", nargs='?', default=None)

    args = parser.parse_args()

    outdir = Path(Path(args.audio).parent, Path(args.audio).stem) #.absolute()
    if args.outdir:
      outdir = Path(args.outdir)
    outdir.mkdir(exist_ok=True)

    analyse(args.audio, outdir)
