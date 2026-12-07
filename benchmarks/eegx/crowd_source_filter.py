"""Pair the 2025 Crowdsourced preparation with Emotiv's released transfer experiment."""

import argparse
import json
from pathlib import Path

import numpy as np


def prepare(native, markers, cache, sampling_128=False):
    import pandas as pd
    from Crowdsourced import Emotiv_process, Windowed_majority_labeling
    from filtering import ab_filter, emotiv_clean, limit_slew_rate

    catalog = json.loads(markers.read_text())["native_markers"]
    cache.mkdir(exist_ok=True, parents=True)
    batches = {"emotiv_30": [], "without_spatial_reference": []}
    ids, labels, pure = [], [], []
    for s, records in sorted(catalog.items(), key=lambda item: int(item[0])):
        stem = records[0]["recording"]
        frame = pd.read_csv(native / (stem + ".csv.gz"))
        if sampling_128 and records[0]["sampling_hz"] == 256:
            # The native EPOC downsampler keeps even counters, including their timestamps.
            counter = next(c for c in frame if c.lower() == "eeg.counter")
            frame = frame.loc[frame[counter] % 2 == 0].reset_index(drop=True)
        metadata = json.loads(
            (native / (stem + ".json")).read_text(encoding="utf-8-sig")
        )
        raw, condition = Emotiv_process(frame, metadata)
        assert raw.shape == (len(condition), 14)
        assert (
            set(np.unique(condition)) == {0, 1}
            and np.count_nonzero(np.diff(condition)) == 1
        )
        for name, signal in (
            ("emotiv_30", emotiv_clean(raw)),
            ("without_spatial_reference", ab_filter(limit_slew_rate(raw))),
        ):
            x, target, subjects = Windowed_majority_labeling(
                signal.T, condition, int(s), 256, 32
            )
            batches[name].append(x.astype("float32"))
            if name == "emotiv_30":
                labels.append(target)
                ids.append(subjects)
                starts = np.arange(0, len(condition) - 255, 32)
                unmixed = condition[starts] == condition[starts + 255]
                np.testing.assert_array_equal(
                    target[unmixed], condition[starts[unmixed]]
                )
                pure.append(unmixed)
            else:
                np.testing.assert_array_equal(target, labels[-1])
                np.testing.assert_array_equal(subjects, ids[-1])
    for name, x in batches.items():
        np.save(cache / (name + ".npy"), np.concatenate(x))
    np.savez(
        cache / "metadata.npz",
        y=np.concatenate(labels),
        ids=np.concatenate(ids),
        pure=np.concatenate(pure),
    )


def replay(cache, matches, pure_only=False, swap_test_reference=False):
    from legacy_probe_cpu import score_data

    previous = json.loads(matches.read_text())
    common = previous["fixed_training"]["eeg2rep"]["train_subjects"]
    reference = previous["held_out"]["eeg2rep"]
    bundled = previous["held_out"]["monster_bundled"]
    with np.load(cache / "metadata.npz") as meta:
        y, ids = meta["y"], meta["ids"]
        keep = meta["pure"] if pure_only else np.ones(len(y), dtype=bool)
    y, ids = y[keep], ids[keep]
    cases = {
        "all_other_reference": (sorted(set(ids.tolist()) - set(reference)), reference),
        "common_reference": (common, reference),
        "common_bundled": (common, bundled),
    }
    results = {}
    rows = np.flatnonzero(keep)
    filters = ("emotiv_30", "without_spatial_reference")
    signals = {
        name: np.load(cache / (name + ".npy"), mmap_mode="r") for name in filters
    }
    for name, other in zip(filters, reversed(filters)):
        test_filter = other if swap_test_reference else name
        results[name] = {}
        for case, (train, test) in cases.items():
            fit, held = np.isin(ids, train), np.isin(ids, test)
            assert not (fit & held).any()
            row = score_data(
                dict(
                    All_train_data=signals[name][rows[fit]],
                    All_train_label=y[fit],
                    test_data=signals[test_filter][rows[held]],
                    test_label=y[held],
                )
            )
            results[name][case] = dict(
                train_subjects=train, test_subjects=test, test_filter=test_filter, **row
            )
        assert (
            results[name]["common_reference"]["readout_sha256"]
            == results[name]["common_bundled"]["readout_sha256"]
        )
    return dict(
        windows=len(y),
        windows_by_subject={str(s): int((ids == s).sum()) for s in np.unique(ids)},
        counts_by_subject_closed_open={
            str(s): np.bincount(y[ids == s], minlength=2).tolist()
            for s in np.unique(ids)
        },
        results=results,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    subs = parser.add_subparsers(dest="mode", required=True)
    pre, run = subs.add_parser("prepare"), subs.add_parser("replay")
    pre.add_argument("--sampling-128", action="store_true")
    run.add_argument(
        "--pure",
        action="store_true",
        help="Exclude windows crossing the condition change",
    )
    run.add_argument(
        "--swap-test-reference",
        action="store_true",
        help="Switch spatial referencing on test windows only",
    )
    for name in ("native", "markers", "cache"):
        pre.add_argument(name, type=Path)
    for name in ("cache", "matches", "output"):
        run.add_argument(name, type=Path)
    args = parser.parse_args()
    if args.mode == "prepare":
        prepare(args.native, args.markers, args.cache, args.sampling_128)
    else:
        args.output.write_text(
            json.dumps(
                replay(args.cache, args.matches, args.pure, args.swap_test_reference),
                indent=2,
            )
            + "\n"
        )
