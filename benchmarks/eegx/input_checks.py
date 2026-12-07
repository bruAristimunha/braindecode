"""Hold the classifier and test windows fixed while changing a documented input convention."""

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from release_replay import (
    encode,
    load_bundle,
    reconstruct,
    recording_windows,
    score_logits,
)


def metrics(logits, y):
    return score_logits(logits, y)[0]


def dreamer(graph, root):
    bundle = load_bundle(root, "dreamer")
    test, train = bundle["test_data"], bundle["All_train_data"]
    y = bundle["test_label"]
    mon = root / "MONSTER-DREAMERA"
    flat = np.load(mon / "DREAMERA_X.npy", mmap_mode="r")
    fold = np.loadtxt(mon / "test_indices_fold_0.txt", dtype=int)
    other = np.setdiff1d(np.arange(len(flat)), fold)
    # Estimate a single amplitude ratio on training rows from both releases.
    old_std = np.median(train[::59].std(axis=-1))
    mon_std = np.median(flat[other[::59]].std(axis=-1))
    multiplier = float(mon_std / old_std)
    ac = test - test.mean(-1, keepdims=True)
    return {
        "train_median_temporal_std": {
            "eeg2rep": float(old_std),
            "monster": float(mon_std),
        },
        "train_amplitude_ratio": multiplier,
        "supplied": metrics(encode(graph, test), y),
        "subtract_channel_window_mean": metrics(encode(graph, ac), y),
        "match_training_amplitude": metrics(encode(graph, test * multiplier), y),
        "center_then_match_training_amplitude": metrics(
            encode(graph, ac * multiplier), y
        ),
    }


def stew(graph, folder, raw_dir, verify_neuralbench=False):
    import mne
    from eegx.channel_identity import EMOTIV_EPOC_CHANNEL_NAMES
    from eegx.data.preprocessing import preprocess
    from scipy.signal import csd, welch
    from sklearn.preprocessing import StandardScaler

    flat = np.load(folder / "STEW_X.npy", mmap_mode="r")
    y = np.load(folder / "STEW_y.npy")
    ids = np.loadtxt(folder / "STEW_subject_id.csv", dtype=int)
    fold = np.loadtxt(folder / "test_indices_fold_0.txt", dtype=int)
    ratings = {
        s: (lo, hi)
        for s, lo, hi in np.loadtxt(raw_dir / "ratings.txt", delimiter=",", dtype=int)
    }
    logits = defaultdict(list)
    replay = {}
    if verify_neuralbench:
        replay = {
            key: []
            for key in (
                "supplied",
                "supplied_with_native_both_edges",
                "native_filter_microvolts",
            )
        }
    truth, rated, correlations, subject_ids = [], [], [], []
    test_subjects = np.unique(ids[fold])
    training_spectra = []
    for subject in np.unique(ids):
        for label, condition in enumerate(("lo", "hi")):
            idx = np.flatnonzero((ids == subject) & (y == label))
            assert (
                len(idx) == 297
                and (np.isin(idx, fold) == (subject in test_subjects)).all()
            )
            windows = flat[idx]
            mounted = reconstruct(windows, 64)
            raw = np.loadtxt(raw_dir / f"sub{subject:02d}_{condition}.txt").T
            assert raw.shape == mounted.shape == (14, 19200)
            filtered = mne.filter.filter_data(raw, 128.0, 0.5, 45.0, verbose=False)
            supplied = mounted.astype("float64")
            if subject not in test_subjects:
                freq, p = welch(filtered, 128, nperseg=1024)
                _, q = welch(supplied, 128, nperseg=1024)
                _, cross = csd(filtered, supplied, 128, nperseg=1024)
                training_spectra.append(
                    np.stack((np.sqrt(q / p), abs(cross) ** 2 / (p * q)), axis=-1)
                )
                continue
            corr = [
                np.corrcoef(np.diff(a), np.diff(b))[0, 1]
                for a, b in zip(raw, mounted, strict=True)
            ]
            correlations.append(float(np.median(corr)))
            assert correlations[-1] > 0.8, (
                f"Recording identity failed for {subject} {condition}"
            )
            normalized = np.clip(
                StandardScaler().fit_transform(filtered.T).T, -15, 15
            ).astype("float32")
            if not truth:
                np.testing.assert_allclose(
                    normalized,
                    preprocess(raw * 1e-6, 128.0, list(EMOTIV_EPOC_CHANNEL_NAMES)),
                    rtol=1e-5,
                    atol=1e-6,
                )
            # Swap Fourier bins between aligned recordings before extracting windows.
            change = np.fft.rfft(filtered - supplied)
            hz = np.fft.rfftfreq(raw.shape[1], d=1 / 128)
            low = np.fft.irfft(change * (hz < 1))
            high = np.fft.irfft(change * (hz >= 35))
            np.testing.assert_allclose(
                supplied + np.fft.irfft(change), filtered, atol=1e-9
            )
            for key, recording in (
                ("supplied", mounted),
                (
                    "supplied_with_native_dc",
                    supplied + (filtered - supplied).mean(axis=1, keepdims=True),
                ),
                ("supplied_with_native_below_1hz", supplied + low),
                ("native_with_supplied_below_1hz", filtered - low),
                ("supplied_with_native_from_35hz", supplied + high),
                ("supplied_with_native_both_edges", supplied + low + high),
                ("supplied_with_native_1_to_35hz", filtered - low - high),
                (
                    "supplied_highpass",
                    mne.filter.filter_data(supplied, 128, 0.5, None, verbose=False),
                ),
                (
                    "supplied_lowpass",
                    mne.filter.filter_data(supplied, 128, None, 45, verbose=False),
                ),
                (
                    "supplied_bandpass",
                    mne.filter.filter_data(supplied, 128, 0.5, 45, verbose=False),
                ),
                ("native_unfiltered_microvolts", raw),
                ("native_filter_microvolts", filtered),
                ("native_filter_standardized_clipped", normalized),
            ):
                epochs = recording_windows(recording, 64)
                if key == "supplied":
                    np.testing.assert_array_equal(epochs, windows)
                logits[key].append(encode(graph, epochs))
                if key in replay:
                    replay[key].append(torch.tensor(epochs, dtype=torch.float32))
            truth.extend(y[idx].tolist())
            rated.extend([int(ratings[subject][label] > 4)] * len(idx))
            subject_ids.extend([subject] * len(idx))
    logits = {key: torch.cat(batches) for key, batches in logits.items()}
    truth, subject_ids = np.asarray(truth), np.asarray(subject_ids)
    correct = {key: values.argmax(1).numpy() == truth for key, values in logits.items()}
    spectra = np.concatenate(training_spectra)
    assert len(training_spectra) == 72 and np.isfinite(spectra).all()
    bands = [(0, 0.5), (0.5, 1), (1, 35), (35, 40), (40, 45), (45, 50)]
    result = {
        "test_subjects": test_subjects.tolist(),
        "training_spectra": {
            "recordings": len(training_spectra),
            "bands_hz": bands,
            "median_amplitude_ratio_and_coherence": [
                np.median(spectra[:, (freq >= lo) & (freq < hi)], axis=(0, 1)).tolist()
                for lo, hi in bands
            ],
        },
        "minimum_recording_median_first_difference_r": min(correlations),
        "changed_rating_labels": int(np.sum(truth != rated)),
        "condition_labels": {
            key: metrics(values, truth) for key, values in logits.items()
        },
        "condition_accuracy_by_subject": {
            str(s): {
                key: float(hit[subject_ids == s].mean()) for key, hit in correct.items()
            }
            for s in np.unique(subject_ids)
        },
        "rating_above_four_on_supplied_eeg": metrics(logits["supplied"], rated),
    }
    if replay:
        from replay_scores import compare

        result["neuralbench_replay"] = {}
        for key, batches in replay.items():
            row, _ = compare(
                torch.nn.Sequential(graph),
                torch.cat(batches),
                torch.as_tensor(truth).long(),
                (47, 256),
                score_kind="logits",
            )
            assert row["confusion"] == result["condition_labels"][key]["confusion"]
            result["neuralbench_replay"][key] = row
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("task", choices=["stew", "dreamer"])
    parser.add_argument("graph", type=Path)
    parser.add_argument("data", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--raw-stew", type=Path)
    parser.add_argument(
        "--stew-neuralbench",
        action="store_true",
        help="Replay the three paired STEW inputs through NeuralBench's test loop.",
    )
    args = parser.parse_args()
    torch.set_num_threads(2)
    model = torch.jit.load(str(args.graph)).eval()
    if args.task == "stew":
        if args.raw_stew is None:
            parser.error(
                "--raw-stew must contain the 96 text recordings and ratings.txt"
            )
        result = stew(model, args.data, args.raw_stew, args.stew_neuralbench)
    else:
        if args.stew_neuralbench:
            parser.error("--stew-neuralbench requires the STEW task")
        result = dreamer(model, args.data)
    args.output.write_text(json.dumps(result, indent=2) + "\n")
