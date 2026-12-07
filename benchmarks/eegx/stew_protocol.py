"""Cross the two published STEW cohorts, window strides and labels with fixed weights."""

import argparse
import json
from pathlib import Path

import mne
import numpy as np
import torch
from eegx.channel_identity import EMOTIV_EPOC_CHANNEL_NAMES
from eegx.data.preprocessing import preprocess
from release_replay import encode, reconstruct, recording_windows, score_logits
from replay_scores import compare


def archive_rating_bounds(ratings, by_subject):
    """Bound the archived errors on every balanced nine-person group with ratings."""
    matrix = {int(s): np.asarray(row["confusion"]) for s, row in by_subject.items()}
    groups = {(0, 1): [], (0, 0): [], (1, 1): []}
    for s, (lo, hi) in ratings.items():
        groups[lo > 4, hi > 4].append(s)
    mixed, low, high = groups[0, 1], groups[0, 0], groups[1, 1]
    assert len(high) == 1 and all((m.sum(axis=1) == 297).all() for m in matrix.values())
    # Equal class totals require either nine mixed subjects or seven plus one of each extreme.
    min_tp_mixed = sum(sorted(matrix[s][1, 1] for s in mixed)[:9])
    min_fp_paired = sum(sorted(matrix[s][0, 1] for s in mixed)[:7]) + min(
        matrix[s][:, 1].sum() for s in low
    )
    assert (
        min_tp_mixed > 2393 and min_fp_paired > 772
    )  # Archived true and false positives.
    return dict(
        missing_subjects=sorted(matrix.keys() - ratings.keys()),
        mixed_subject_count=len(mixed),
        both_low_subjects=list(map(int, low)),
        both_high_subjects=list(map(int, high)),
        nine_mixed_min_true_positives=int(min_tp_mixed),
        seven_mixed_plus_two_extremes_min_false_positives=int(min_fp_paired),
    )


def run(root, native_dir, manifest, results_dir):
    data = root / "MONSTER-STEW"
    flat = np.load(data / "STEW_X.npy", mmap_mode="r")
    labels = np.load(data / "STEW_y.npy")
    ids = np.loadtxt(data / "STEW_subject_id.csv", dtype=int)
    indices = np.loadtxt(data / "test_indices_fold_0.txt", dtype=int)
    bank = manifest["datasets"]["stew"]["banks"]["subject_holdout/241"]
    cohorts = {
        "monster_fold_0": np.unique(ids[indices]).tolist(),
        "december": sorted(
            int(s) for s, part in bank["subjects"].items() if part == "test"
        ),
    }
    ratings = {
        s: (lo, hi)
        for s, lo, hi in np.loadtxt(
            native_dir / "ratings.txt", delimiter=",", dtype=int
        )
    }
    model = torch.jit.load(str(root / "stew.pt")).eval()
    scores = {"supplied": [], "native_fir_uv": [], "december_preprocess": []}
    subject, condition, rating, offset = [], [], [], []
    december_eeg = []
    for s in sorted(set(cohorts["december"]) | set(cohorts["monster_fold_0"])):
        for label, suffix in enumerate(("lo", "hi")):
            released = flat[(ids == s) & (labels == label)]
            raw = np.loadtxt(native_dir / f"sub{s:02d}_{suffix}.txt").T
            for key, signal in (
                ("supplied", reconstruct(released, 64)),
                (
                    "native_fir_uv",
                    mne.filter.filter_data(raw, 128, 0.5, 45, verbose=False),
                ),
                (
                    "december_preprocess",
                    preprocess(raw * 1e-6, 128, EMOTIV_EPOC_CHANNEL_NAMES),
                ),
            ):
                windows = recording_windows(signal, 32)
                assert windows.shape == (593, 14, 256)
                if key == "supplied":
                    np.testing.assert_array_equal(windows[::2], released)
                if key == "december_preprocess" and s in cohorts["december"]:
                    december_eeg.append(torch.tensor(windows))
                scores[key].append(encode(model, windows))
            subject.extend([s] * len(windows))
            condition.extend([label] * len(windows))
            rated = int(ratings[s][label] > 4) if s in ratings else -1
            rating.extend([rated] * len(windows))
            offset.extend(range(0, 32 * len(windows), 32))
    condition, rating, offset = map(np.asarray, (condition, rating, offset))
    scores = {key: torch.cat(chunks) for key, chunks in scores.items()}
    results = {}
    for name, members in cohorts.items():
        held = np.isin(subject, members)
        results[name] = {}
        for stride in (32, 64):
            keep = held & (offset % stride == 0)
            known = keep & (rating >= 0)
            results[name][stride] = {
                key: {
                    target: score_logits(values[rows], truth[rows])[0]
                    for target, truth, rows in (
                        ("condition", condition, keep),
                        ("condition_on_rated", condition, known),
                        ("rating_above_four", rating, known),
                    )
                }
                for key, values in scores.items()
            }
    baseline = results["monster_fold_0"][64]
    previous = json.loads((results_dir / "stew-inputs.json").read_text())
    for key, prev_key in (
        ("supplied", "supplied"),
        ("native_fir_uv", "native_filter_microvolts"),
        ("december_preprocess", "native_filter_standardized_clipped"),
    ):
        assert (
            baseline[key]["condition"]["confusion"]
            == previous["condition_labels"][prev_key]["confusion"]
        )
    assert (
        baseline["supplied"]["rating_above_four"]["confusion"]
        == previous["rating_above_four_on_supplied_eeg"]["confusion"]
    )
    target = torch.from_numpy(condition[np.isin(subject, cohorts["december"])])
    assert len(target) == bank["counts"]["test"]
    replay, _ = compare(
        torch.nn.Sequential(model),
        torch.cat(december_eeg),
        target,
        (47, 256),
        score_kind="logits",
    )
    assert (
        replay["confusion"]
        == results["december"][32]["december_preprocess"]["condition"]["confusion"]
    )
    by_subject = json.loads((results_dir / "stew-release.json").read_text())[
        "monster_by_subject"
    ]
    return dict(
        test_subjects=cohorts,
        stride_in_samples=results,
        december_neuralbench=replay,
        archive_rating_bounds=archive_rating_bounds(ratings, by_subject),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("root", "native_dir", "manifest", "results_dir", "output"):
        parser.add_argument(arg, type=Path)
    args = parser.parse_args()
    torch.set_num_threads(2)
    result = run(
        args.root,
        args.native_dir,
        json.loads(args.manifest.read_text()),
        args.results_dir,
    )
    args.output.write_text(json.dumps(result, indent=2) + "\n")
