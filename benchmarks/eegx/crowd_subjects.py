"""Match the two Crowdsourced releases from EEG alone, then cross their subject splits."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from release_replay import (
    encode,
    fit_binary_readout,
    load_bundle,
    reconstruct,
    score_binary,
    train_binary_readout,
)
from scipy.signal import correlate, periodogram
from sklearn.metrics import roc_auc_score


def ordered_runs(x):
    def key(block):
        return hashlib.sha256(block.tobytes()).digest()

    starts = {key(row[:, :-32]): i for i, row in enumerate(x)}
    ends = {key(row[:, 32:]): i for i, row in enumerate(x)}
    assert len(starts) == len(ends) == len(x)
    successor = {ends[k]: starts[k] for k in starts.keys() & ends.keys()}
    runs = []
    for first in sorted(set(range(len(x))) - set(successor.values())):
        indices = [first]
        while indices[-1] in successor:
            indices.append(successor[indices[-1]])
        runs.append(np.array(indices))
    assert len(runs) == 26 and sum(map(len, runs)) == len(x)
    return runs


def normalized_correlation(signal, query):
    query = query - query.mean()
    n = len(query)
    sums = np.r_[0, np.cumsum(signal)]
    squares = np.r_[0, np.cumsum(signal**2)]
    energy = squares[n:] - squares[:-n] - (sums[n:] - sums[:-n]) ** 2 / n
    return correlate(signal, query, mode="valid", method="fft") / (
        np.linalg.norm(query) * np.sqrt(energy.clip(1e-12))
    )


def match_recording(source, references):
    # Four channels set each lag. The other ten independently check the match.
    scores, validation = [], []
    for ref in references:
        discovery, other = [], []
        for fraction in (0.25, 0.50, 0.75):
            t = int(source.shape[1] * fraction)
            length, radius = 512, 512
            query = source[:, t : t + length]
            segment = ref[:, t - radius : t + length + radius]
            curve = np.median(
                [
                    normalized_correlation(signal, anchor)
                    for signal, anchor in zip(segment[:4], query[:4], strict=True)
                ],
                axis=0,
            )
            lag = int(curve.argmax())
            discovery.append(curve[lag])
            paired = segment[4:, lag : lag + length]
            other.extend(
                np.corrcoef(a, b)[0, 1] for a, b in zip(query[4:], paired, strict=True)
            )
        scores.append(np.median(discovery))
        validation.append(np.median(other))
    rank = np.argsort(scores)
    j = rank[-1]
    assert np.argmax(validation) == j
    return j, dict(
        matching_channels_median_r=scores[j],
        runner_up_r=scores[rank[-2]],
        independent_channels_median_r=validation[j],
        independent_runner_up_r=sorted(validation)[-2],
    )


def run(root, output, *, neuralbench=False):
    bundle = load_bundle(root, "crowd")
    n_train = len(bundle["All_train_label"])
    old = np.concatenate([bundle["All_train_data"], bundle["test_data"]]).astype(
        "float32"
    )
    old_labels = np.r_[bundle["All_train_label"], bundle["test_label"]]
    folder = root / "MONSTER-Crowd"
    flat = np.load(folder / "CrowdSourced_X.npy", mmap_mode="r")
    labels = np.load(folder / "CrowdSourced_y.npy")
    subjects = np.loadtxt(folder / "CrowdSourced_subject_id.csv", dtype=int)
    fold = np.loadtxt(folder / "test_indices_fold_0.txt", dtype=int)
    recordings = sorted(set(zip(subjects.tolist(), labels.tolist())))
    references = [
        reconstruct(flat[(subjects == s) & (labels == y)], 32).astype("float64")
        for s, y in recordings
    ]
    matched = []
    old_subjects = np.full(len(old), -1)
    for ix in ordered_runs(old):
        recording = reconstruct(old[ix], 32).astype("float64")
        j, stats = match_recording(recording, references)
        subject, label = recordings[j]
        assert stats["matching_channels_median_r"] > 0.55
        assert stats["independent_channels_median_r"] > 0.55
        assert np.all(old_labels[ix] == label) and len(np.unique(ix < n_train)) == 1
        old_subjects[ix] = subject
        matched.append(dict(subject=subject, label=label, windows=len(ix), **stats))
    assert sorted((r["subject"], r["label"]) for r in matched) == recordings
    assert (old_subjects >= 0).all()
    old_test = np.unique(old_subjects[n_train:]).tolist()
    assert not set(old_test).intersection(old_subjects[:n_train])
    groups = {
        "eeg2rep": old_test,
        "monster_fold_0": np.unique(subjects[fold]).tolist(),
        "monster_bundled": [9, 10, 11],
    }
    graph = torch.jit.load(str(root / "crowd.pt")).eval()
    results, fixed_training, leave_one_out = {}, {}, {}
    for release, waveforms, targets, ids in [
        ("eeg2rep", old, old_labels, old_subjects),
        ("monster", flat, labels, subjects),
    ]:
        features = encode(graph, waveforms)
        results[release] = {}
        for name, group in groups.items():
            mask = np.isin(ids, group)
            scores, _, _ = fit_binary_readout(
                features[~mask], targets[~mask], features[mask], targets[mask]
            )
            results[release][name] = dict(train_windows=int((~mask).sum()), **scores)

        # One fit scores both disjoint test cohorts, so even the learned coefficients stay fixed.
        cohorts = {key: groups[key] for key in ("eeg2rep", "monster_bundled")}
        assert set(cohorts["eeg2rep"]).isdisjoint(cohorts["monster_bundled"])
        test = np.isin(ids, np.concatenate(list(cohorts.values())))
        readout = train_binary_readout(features[~test], targets[~test])
        probability = readout.predict_proba(features[test])[:, 1]
        prediction = readout.predict(features[test])
        # O1 and O2 are columns 6 and 7 in the released EPOC montage.
        hz, power = periodogram(waveforms[:, 6:8], fs=128, window="hann", axis=-1)
        alpha = power[:, :, (hz >= 8) & (hz <= 12)].sum(-1).mean(-1)
        sign = 1 if roc_auc_score(targets[~test], alpha[~test]) >= 0.5 else -1

        def score_group(group):
            keep = np.isin(ids[test], group)
            row = score_binary(
                targets[test][keep], prediction[keep], probability[keep]
            )[0]
            row["occipital_alpha_auroc"] = roc_auc_score(
                targets[test][keep], sign * alpha[test][keep]
            )
            return row

        fixed_training[release] = dict(
            train_subjects=np.unique(ids[~test]).tolist(),
            train_windows=int((~test).sum()),
            alpha_score_sign_from_training=sign,
            by_cohort={key: score_group(group) for key, group in cohorts.items()},
            by_subject={str(s): score_group([s]) for s in np.unique(ids[test])},
        )
        if neuralbench:
            from neuralbench.baselines import SklearnBaselineModel
            from replay_scores import compare
            from sklearn.pipeline import make_pipeline
            from sklearn.preprocessing import FunctionTransformer

            raw_probe = make_pipeline(
                FunctionTransformer(lambda x: encode(graph, np.asarray(x)).numpy()),
                readout,
            )
            net = SklearnBaselineModel(raw_probe, "classifier", 2)
            replay = {}
            for key, group in cohorts.items():
                held = np.isin(ids, group)
                row, proba = compare(
                    net,
                    torch.tensor(waveforms[held], dtype=torch.float32),
                    torch.as_tensor(targets[held]).long(),
                    (47, 256),
                    score_kind="probabilities",
                )
                np.testing.assert_array_equal(proba.argmax(1), prediction[held[test]])
                replay[key] = row
            fixed_training[release]["neuralbench_replay"] = replay

        # Give all 13 participants one held-out prediction per window.
        pred = np.empty_like(targets)
        prob = np.empty(len(ids))
        subject_scores = {}
        for subject in np.unique(ids):
            held = ids == subject
            row, prob[held], pred[held] = fit_binary_readout(
                features[~held], targets[~held], features[held], targets[held]
            )
            subject_scores[str(subject)] = row["balanced_accuracy"]
        leave_one_out[release] = dict(
            balanced_accuracy_by_subject=subject_scores,
            subject_mean_balanced_accuracy=float(
                np.mean(list(subject_scores.values()))
            ),
            pooled=score_binary(targets, pred, prob)[0],
        )
    output.write_text(
        json.dumps(
            dict(
                held_out=groups,
                scores=results,
                fixed_training=fixed_training,
                leave_one_subject_out=leave_one_out,
                recording_matches=matched,
            ),
            indent=2,
        )
        + "\n"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument(
        "--neuralbench",
        action="store_true",
        help="Verify the two fixed-classifier cohorts through the NeuralBench test loop.",
    )
    args = parser.parse_args()
    torch.set_num_threads(2)
    run(args.root, args.output, neuralbench=args.neuralbench)
