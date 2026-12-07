"""Check native eyes-open/closed markers and test subject-specific score shifts."""

import argparse
import json
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from crowd_subjects import match_recording, ordered_runs
from release_replay import (
    encode,
    load_bundle,
    reconstruct,
    score_binary,
    train_binary_readout,
)
from scipy.signal import butter, periodogram, sosfiltfilt
from sklearn.metrics import roc_auc_score


def native_posterior(path, data, rate, blocks, conditions):
    """Check electrode contact and an individual alpha band on later raw EEG."""
    quality = pd.read_csv(path, usecols=["CQ.O1", "CQ.O2"]).to_numpy()
    assert len(quality) == len(data)
    contact, spectra, labels, early = {}, [], [], []
    width = 2 * rate
    for start, end, label in conditions:
        marked = (data[:, 0] >= start) & (data[:, 0] < end)
        observed = quality[marked]
        observed = observed[np.isfinite(observed).all(axis=1)]
        contact[label] = dict(
            samples=int(marked.sum()),
            both_observed=len(observed),
            both_cq4=int((observed == 4).all(axis=1).sum()),
            interpolated=int(np.count_nonzero(data[marked, 2])),
        )
        for first, last in blocks:
            times = data[first:last, 0]
            for calibration, a, b in (
                (True, start, start + 30),
                (False, start + 32, end),
            ):
                lo, hi = first + np.searchsorted(times, [a, b])
                n = (hi - lo) // width
                if n == 0:
                    continue
                # Native EPOC order places O1/O2 after six other EEG channels.
                windows = data[lo : lo + n * width, 9:11].reshape(n, width, 2)
                hz, power = periodogram(windows, fs=rate, window="hann", axis=1)
                spectra.append(power.mean(axis=-1))
                labels.extend([label] * n)
                early.extend([calibration] * n)
    labels, early = np.asarray(labels), np.asarray(early)
    powers = np.concatenate(spectra)
    counts = {
        phase: np.bincount(labels[keep], minlength=2).tolist()
        for phase, keep in (("first_30s", early), ("after_32s", ~early))
    }
    assert min(counts["first_30s"]) > 0 and min(counts["after_32s"]) > 0

    def band_db(low, high):
        return 10 * np.log10(powers[:, (hz >= low) & (hz <= high)].sum(axis=1))

    def contrast(db, keep):
        return np.median(db[keep & (labels == 0)]) - np.median(db[keep & (labels == 1)])

    centers = np.arange(6.0, 14.5, 0.5)
    best = max(
        centers, key=lambda center: contrast(band_db(center - 1, center + 1), early)
    )
    result = {}
    for name, limits in (
        ("canonical", (8.0, 12.0)),
        ("individual", (best - 1, best + 1)),
    ):
        db = band_db(*limits)
        result[name] = dict(
            band_hz=list(limits),
            later_closed_minus_open_db=contrast(db, ~early),
            later_eyes_open_auroc=roc_auc_score(labels[~early], -db[~early]),
        )
    return dict(contact=contact, nonoverlapping_windows_closed_open=counts, **result)


def native_segments(root):
    from eegx.data.adapters.crowdsourced import intervals, read_recording
    from eegx.data.download import crowdsourced

    crowdsourced(root)
    audit, signals, posterior = [], [], {}
    sos = butter(3, [2, 30], fs=128, btype="bandpass", output="sos")
    for path in sorted(root.glob("*.csv.gz")):
        stem = path.name.removesuffix(".csv.gz")
        metadata = json.loads((root / (stem + ".json")).read_text(encoding="utf-8-sig"))
        data, rate, _, blocks = read_recording(path)
        conditions = intervals(metadata)
        posterior[stem] = native_posterior(path, data, rate, blocks, conditions)
        for start, end, label in conditions:
            segment = data[(data[:, 0] >= start) & (data[:, 0] < end)]
            signals.append(sosfiltfilt(sos, segment[:: int(rate // 128), 3:].T))
            audit.append(
                dict(
                    recording=stem,
                    device=stem.split("_")[1],
                    marker=label,
                    sampling_hz=rate,
                    samples=len(segment),
                    interpolated=int(np.count_nonzero(segment[:, 2])),
                )
            )
    assert len(signals) == 26
    return signals, audit, sos, posterior


def score(y, margin, cut=0):
    return score_binary(y, margin > cut, margin)[0]


def holdout_distribution(features, labels, subjects, members):
    rows = {}
    people = np.unique(subjects).tolist()
    for group in combinations(people, len(members)):
        held = np.isin(subjects, group)
        model = train_binary_readout(features[~held], labels[~held])
        pred = model.predict(features[held])
        recalls = [(pred[labels[held] == c] == c).mean() for c in (0, 1)]
        rows[group] = float(np.mean(recalls))
    values = np.array(list(rows.values()))
    actual = rows[tuple(sorted(members))]
    return dict(
        count=len(rows),
        observed=actual,
        at_or_above_observed=int((values >= actual).sum()),
        at_or_below_observed=int((values <= actual).sum()),
        quantiles_05_50_95=np.quantile(values, [0.05, 0.5, 0.95]).tolist(),
        min=float(values.min()),
        max=float(values.max()),
    )


def run(root, matches, native_dir):
    held = matches["held_out"]
    cohorts = {k: held[k] for k in ("eeg2rep", "monster_bundled")}
    folder = root / "MONSTER-Crowd"
    flat = np.load(folder / "CrowdSourced_X.npy", mmap_mode="r")
    y = np.load(folder / "CrowdSourced_y.npy")
    ids = np.loadtxt(folder / "CrowdSourced_subject_id.csv", dtype=int)
    refs, info, sos, posterior = native_segments(native_dir)
    matched = {}
    for s in np.unique(ids):
        files = []
        for c in (0, 1):
            recording = reconstruct(flat[(ids == s) & (y == c)], 32)
            j, stats = match_recording(sosfiltfilt(sos, recording.astype(float)), refs)
            assert info[j]["marker"] == c
            assert stats["independent_channels_median_r"] > 0.35
            assert (
                stats["independent_channels_median_r"]
                - stats["independent_runner_up_r"]
                > 0.12
            )
            files.append(dict(**info[j], **stats))
        assert files[0]["recording"] == files[1]["recording"]
        matched[str(s)] = files
    assert len({v[0]["recording"] for v in matched.values()}) == 13

    data = load_bundle(root, "crowd")
    old = np.concatenate((data["All_train_data"], data["test_data"])).astype("float32")
    old_y = np.r_[data["All_train_label"], data["test_label"]]
    old_ids = np.full(len(old), -1)
    old_clock = np.full(len(old), -1)
    for ix, row in zip(ordered_runs(old), matches["recording_matches"], strict=True):
        assert len(ix) == row["windows"] and (old_y[ix] == row["label"]).all()
        old_ids[ix] = row["subject"]
        old_clock[ix] = np.arange(len(ix))
    assert (old_ids >= 0).all()
    clock = np.full(len(flat), -1)
    for s in np.unique(ids):
        for c in (0, 1):
            ix = np.flatnonzero((ids == s) & (y == c))
            clock[ix] = np.arange(len(ix))

    graph = torch.jit.load(str(root / "crowd.pt")).eval()
    results = {}
    for release, x, labels, subjects, starts in [
        ("eeg2rep", old, old_y, old_ids, old_clock),
        ("monster", flat, y, ids, clock),
    ]:
        train = ~np.isin(subjects, np.concatenate(list(cohorts.values())))
        features = encode(graph, x)
        clf = train_binary_readout(features[train], labels[train])
        margin = clf.decision_function(features)
        hz, psd = periodogram(x[:, 6:8], fs=128, window="hann", axis=-1)
        alpha = psd[:, :, (hz >= 8) & (hz <= 12)].sum(-1).mean(-1)
        broad = psd[:, :, (hz >= 2) & (hz <= 30)].sum(-1).mean(-1)
        rel = alpha / broad
        assert (alpha > 0).all() and (broad > 0).all()
        # First 30 s of each labelled condition calibrate one intercept. Leave a two-second guard.
        calibration = (starts * 32 + 256) <= 30 * 128
        evaluation = starts * 32 >= 32 * 128
        calibrated = margin.copy()
        row = dict(by_subject={}, by_cohort={})
        for s in np.unique(subjects[~train]):
            person = subjects == s
            med = [
                float(np.median(margin[person & calibration & (labels == c)]))
                for c in (0, 1)
            ]
            cut = float(np.mean(med))
            calibrated[person] -= cut
            db = [
                float(np.median(10 * np.log10(alpha[person & (labels == c)])))
                for c in (0, 1)
            ]
            row["by_subject"][str(s)] = dict(
                device=matched[str(s)][0]["device"],
                calibration_threshold=cut,
                median_margin_closed_open=med,
                alpha_db_closed_minus_open=db[0] - db[1],
                alpha_auroc=roc_auc_score(labels[person], -alpha[person]),
                relative_alpha_auroc=roc_auc_score(labels[person], -rel[person]),
                default=score(labels[person & evaluation], margin[person & evaluation]),
                calibrated=score(
                    labels[person & evaluation], calibrated[person & evaluation]
                ),
            )
        for name, members in cohorts.items():
            group = np.isin(subjects, members)
            all_windows = score(labels[group], margin[group])
            assert (
                all_windows["confusion"]
                == matches["fixed_training"][release]["by_cohort"][name]["confusion"]
            )
            keep = group & evaluation
            nonoverlap = group & (starts % 8 == 0)
            row["by_cohort"][name] = dict(
                full=all_windows,
                nonoverlapping=score(labels[nonoverlap], margin[nonoverlap]),
                evaluation_only=score(labels[keep], margin[keep]),
                calibrated=score(labels[keep], calibrated[keep]),
                alpha_auroc=roc_auc_score(labels[group], -alpha[group]),
                relative_alpha_auroc=roc_auc_score(labels[group], -rel[group]),
                exhaustive_holdouts=holdout_distribution(
                    features, labels, subjects, members
                ),
            )
            np.testing.assert_allclose(
                row["by_cohort"][name]["exhaustive_holdouts"]["observed"],
                matches["scores"][release][name]["balanced_accuracy"],
                atol=1e-12,
            )
        results[release] = row
    return dict(
        native_markers=matched,
        native_posterior={
            s: posterior[rows[0]["recording"]] for s, rows in matched.items()
        },
        results=results,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("matches", type=Path)
    parser.add_argument("native_dir", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(2)
    result = run(args.root, json.loads(args.matches.read_text()), args.native_dir)
    args.output.write_text(json.dumps(result, indent=2) + "\n")
