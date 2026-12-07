"""Identify STEW release filtering and separate threshold shifts from ranking changes."""

import argparse
import json
from math import comb
from pathlib import Path

import mne
import numpy as np
import torch
from release_replay import encode, reconstruct, recording_windows, score_binary
from scipy.signal import cheb2ord, cheby2, sosfiltfilt
from sklearn.metrics import roc_curve


def nine_subject_scores(participant_accuracy):
    """Count every nine-person score exactly, with 594 balanced windows per person."""
    counts = np.zeros((10, 9 * 594 + 1), dtype=np.int64)
    counts[0, 0] = 1
    for acc in participant_accuracy.values():
        n = round(acc * 594)
        np.testing.assert_allclose(acc, n / 594)
        for k in range(9, 0, -1):
            counts[k, n:] += counts[k - 1, : counts.shape[1] - n]
    mass = counts[9]
    total = int(mass.sum())
    assert total == comb(48, 9)
    percentiles = np.searchsorted(np.cumsum(mass), total * np.array([0.05, 0.5, 0.95]))
    # The archived matrix classified 1901 low and 2393 high windows correctly.
    target = 1901 + 2393
    return dict(
        n_subsets=total,
        quantiles_05_50_95=(percentiles / (9 * 594)).tolist(),
        fraction_reaching_archive_accuracy=float(mass[target:].sum() / total),
        subsets_matching_correct_total=int(mass[target]),
    )


def run(root, native_dir):
    folder = root / "MONSTER-STEW"
    flat = np.load(folder / "STEW_X.npy", mmap_mode="r")
    y = np.load(folder / "STEW_y.npy")
    ids = np.loadtxt(folder / "STEW_subject_id.csv", dtype=int)
    fold = np.loadtxt(folder / "test_indices_fold_0.txt", dtype=int)
    test = np.isin(ids, np.unique(ids[fold]))
    assert test.sum() == len(fold) == 7128
    # Training spectra fix the passband, ripple, stopband attenuation and order.
    order, wn = cheb2ord([0.5, 40], [0.1, 48], 1, 40, fs=128)
    assert order == 6
    sos = cheby2(order, 40, wn, btype="bandpass", fs=128, output="sos")
    graph = torch.jit.load(str(root / "stew.pt")).eval()
    scores = {key: np.empty(len(y)) for key in ("supplied", "reconstructed", "mne")}
    interior = np.zeros(len(y), dtype=bool)
    errors = []
    for subject in np.unique(ids):
        for label, condition in enumerate(("lo", "hi")):
            ix = np.flatnonzero((ids == subject) & (y == label))
            supplied = reconstruct(flat[ix], 64)
            raw = np.loadtxt(native_dir / f"sub{subject:02d}_{condition}.txt").T
            assert raw.shape == supplied.shape == (14, 19200) and len(ix) == 297
            rebuilt = np.ascontiguousarray(sosfiltfilt(sos, raw, axis=-1))
            error = rebuilt - supplied
            errors.append(
                dict(
                    subject=int(subject),
                    condition=condition,
                    relative_rms=float(
                        np.linalg.norm(error) / np.linalg.norm(supplied)
                    ),
                    max_abs_uv=float(np.max(np.abs(error))),
                    equal_float32=int(np.sum(rebuilt.astype("float32") == supplied)),
                )
            )
            prepared = mne.filter.filter_data(raw, 128, 0.5, 45, verbose=False)
            for key, recording in (
                ("supplied", supplied),
                ("reconstructed", rebuilt),
                ("mne", prepared),
            ):
                logits = encode(graph, recording_windows(recording, 64)).numpy()
                scores[key][ix] = logits[:, 1] - logits[:, 0]
            starts = np.arange(len(ix)) * 64
            interior[ix] = (starts >= 10 * 128) & (
                starts + 256 <= raw.shape[1] - 10 * 128
            )
    assert np.isfinite(np.stack(list(scores.values()))).all()
    result = dict(
        order=order,
        critical_hz=wn.tolist(),
        coefficients=sos.tolist(),
        recordings=errors,
        total_samples=len(errors) * 14 * 19200,
        test_subjects=np.unique(ids[test]).tolist(),
        conditions={},
    )
    for key, margin in scores.items():
        false_positive, true_positive, thresholds = roc_curve(y[~test], margin[~test])
        cut = float(thresholds[np.argmax(true_positive - false_positive)])
        assert np.isfinite(cut)
        result["conditions"][key] = dict(
            train_only_margin_threshold=cut,
            default=score_binary(y[test], margin[test] > 0, margin[test])[0],
            calibrated=score_binary(y[test], margin[test] >= cut, margin[test])[0],
            interior_default=score_binary(
                y[test & interior], margin[test & interior] > 0, margin[test & interior]
            )[0],
            participant_accuracy={
                str(s): float(((margin[ids == s] > 0) == y[ids == s]).mean())
                for s in np.unique(ids)
            },
            median_test_margin_by_condition=[
                float(np.median(margin[test & (y == c)])) for c in (0, 1)
            ],
        )
        result["conditions"][key]["nine_subject_scores"] = nine_subject_scores(
            result["conditions"][key]["participant_accuracy"]
        )
    result["changed_decisions_all_28512"] = int(
        np.sum((scores["supplied"] > 0) != (scores["reconstructed"] > 0))
    )
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("native_dir", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(2)
    args.output.write_text(json.dumps(run(args.root, args.native_dir), indent=2) + "\n")
