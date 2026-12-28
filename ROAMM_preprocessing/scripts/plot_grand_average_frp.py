#!/usr/bin/env python3
"""Compute and plot the grand-average raw fixation-related potential (FRP)."""

from pathlib import Path
import argparse

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mne
import numpy as np
import pandas as pd


SFREQ = 256.0
TMIN, TMAX = -0.5, 1.0

# Channel order must match the exported ROAMM EEG arrays.
EEG_CHANNELS = [
    "Fp1", "AF7", "AF3", "F1", "F3", "F5", "F7", "FT7",
    "FC5", "FC3", "FC1", "C1", "C3", "C5", "T7", "TP7",
    "CP5", "CP3", "CP1", "P1", "P3", "P5", "P7", "P9",
    "PO7", "PO3", "O1", "Iz", "Oz", "POz", "Pz", "CPz",
    "Fpz", "Fp2", "AF8", "AF4", "Afz", "Fz", "F2", "F4",
    "F6", "F8", "FT8", "FC6", "FC4", "FC2", "FCz", "Cz",
    "C2", "C4", "C6", "T8", "TP8", "CP6", "CP4", "CP2",
    "P2", "P4", "P6", "P8", "P10", "PO8", "PO4", "O2",
]


def subject_average(events_subject, eeg_dir, offsets):
    """Average valid fixation epochs across runs for one participant."""

    subject = events_subject["subject_id"].iloc[0]
    epoch_sum = np.zeros((len(EEG_CHANNELS), len(offsets)), dtype=np.float64)
    n_used = 0

    for run_num, run_events in events_subject.groupby("run_num", sort=True):
        eeg_path = eeg_dir / f"{subject}_run{run_num}_eeg.npy"
        eeg = np.load(eeg_path, mmap_mode="r")  # channels × samples, in V

        if eeg.ndim != 2 or eeg.shape[0] != len(EEG_CHANNELS) or not eeg.shape[1]:
            raise ValueError(f"Unexpected EEG shape in {eeg_path}: {eeg.shape}")

        n_samples = eeg.shape[1]
        latencies = pd.to_numeric(
            run_events["latency"], errors="coerce"
        ).to_numpy(dtype=float)

        for latency in latencies:
            if (
                not np.isfinite(latency)
                or latency != np.floor(latency)
                or not 1 <= latency <= n_samples
            ):
                continue

            # Convert Julia's one-based indexing to Python's zero-based indexing.
            sample_indices = int(latency) - 1 + offsets

            # Exclude epochs crossing run boundaries.
            if sample_indices[0] < 0 or sample_indices[-1] >= n_samples:
                continue

            epoch = np.asarray(eeg[:, sample_indices], dtype=np.float64)

            if not np.isfinite(epoch).all():
                continue

            epoch_sum += epoch
            n_used += 1

    if n_used == 0:
        raise ValueError(f"No valid epochs for {subject}")

    return epoch_sum / n_used


def make_evoked(grand_avg_v, offsets, n_subjects):
    """Create an MNE Evoked object using template electrode locations."""

    info = mne.create_info(EEG_CHANNELS, sfreq=SFREQ, ch_types="eeg")
    montage = mne.channels.make_standard_montage("standard_1020")
    info.set_montage(montage, match_case=False, on_missing="raise")

    return mne.EvokedArray(
        grand_avg_v,
        info,
        tmin=offsets[0] / SFREQ,
        nave=n_subjects,
        comment="Grand-average raw FRP",
    )


def plot_butterfly_only(evoked, out_dir):
    """Plot all EEG channels coloured by electrode position."""

    fig = evoked.plot(
        picks="eeg",
        spatial_colors=True,
        gfp=False,
        time_unit="ms",
        show=False,
        titles="Grand-average raw FRP",
    )

    for ax in fig.axes:
        ax.grid(False)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    fig.set_size_inches(10, 5)
    fig.savefig(
        out_dir / "grand_average_raw_frp_butterfly.svg",
        bbox_inches="tight",
    )
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)

    parser.add_argument(
        "--events",
        type=Path,
        default=Path("/scratch/data/ROAMM/outputs/preprocessing/05_roamm_b2b_events.csv"),
    )
    parser.add_argument(
        "--eeg-dir",
        type=Path,
        default=Path("/scratch/data/ROAMM/outputs/eeg"),
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=Path(__file__).resolve().parents[2] / "plots/final_figures/roamm",
    )

    args = parser.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    offsets = np.arange(
        round(TMIN * SFREQ),
        round(TMAX * SFREQ) + 1,
        dtype=int,
    )

    events = pd.read_csv(
        args.events,
        usecols=["subject_id", "run_num", "latency"],
    )
    events["subject_id"] = events["subject_id"].astype(str)
    events["run_num"] = pd.to_numeric(events["run_num"], errors="raise").astype(int)

    # Compute one average FRP per participant.
    subject_frps = [
        subject_average(sub_events, args.eeg_dir, offsets)
        for _, sub_events in events.groupby("subject_id", sort=True)
    ]

    # Give each participant equal weight.
    grand_avg_v = np.mean(np.stack(subject_frps), axis=0)

    evoked = make_evoked(grand_avg_v, offsets, len(subject_frps))
    plot_butterfly_only(evoked, args.out_dir)

    print(f"Grand-average FRP saved for {len(subject_frps)} participants.")


if __name__ == "__main__":
    main()