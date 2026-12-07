"""Compare the EEG2Rep and MONSTER releases using fixed October EEG-X weights."""

import argparse
import hashlib
import json
import platform
from collections import Counter
from pathlib import Path

import numpy as np
import sklearn
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    confusion_matrix,
    roc_auc_score,
)
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

BUNDLES = {
    "stew": (
        "STEW",
        "f4943d2ded467d56227e03a96a2f1f39296bf9b3d5d160190d52a36393bd4194",
    ),
    "crowd": (
        "Crowdsource",
        "fb9e5a4bb12a5de6cf676e41ee01b6c598056bdde8d378a4c559cb0e2dd34155",
    ),
    "dreamer": (
        "DREAMER",
        "522df7559540bf323858dc9bde1613fcf14d315eee11834f3c10269b416e14eb",
    ),
}


def reconstruct(windows, stride):
    """Join equal-length windows after checking every recorded overlap."""
    np.testing.assert_array_equal(windows[:-1, :, stride:], windows[1:, :, :-stride])
    tail = windows[1:, :, -stride:].transpose(1, 0, 2).reshape(windows.shape[1], -1)
    return np.concatenate((windows[0], tail), axis=1)


def recording_windows(recording, stride):
    return np.lib.stride_tricks.sliding_window_view(recording, 256, axis=1)[
        :, ::stride
    ].transpose(1, 0, 2)


@torch.inference_mode()
def encode(model, x):
    return torch.cat(
        [
            model(torch.tensor(batch, dtype=torch.float32))
            for batch in np.array_split(x, (len(x) + 63) // 64)
        ]
    )


def score_binary(test_y, pred, p):
    return (
        {
            "windows": len(test_y),
            "confusion": confusion_matrix(test_y, pred, labels=[0, 1]).tolist(),
            "accuracy": accuracy_score(test_y, pred),
            "balanced_accuracy": balanced_accuracy_score(test_y, pred),
            "auroc": roc_auc_score(test_y, p),
            "predictions_sha256": hashlib.sha256(
                pred.astype("uint8").tobytes()
            ).hexdigest(),
        },
        p,
        pred,
    )


def score_logits(logits, y):
    return score_binary(y, logits.argmax(1).numpy(), logits.softmax(1)[:, 1].numpy())


def train_binary_readout(train, train_y):
    return make_pipeline(
        StandardScaler(), LogisticRegression(max_iter=1000, random_state=3407)
    ).fit(train, train_y)


def fit_binary_readout(train, train_y, test, test_y):
    readout = train_binary_readout(train, train_y)
    return score_binary(
        test_y, readout.predict(test), readout.predict_proba(test)[:, 1]
    )


def ids_for_windows(x, flat):
    def signature(row):
        return hashlib.sha256(
            np.asarray(row, dtype="<f4", order="C").tobytes()
        ).digest()

    lookup = {signature(row): i for i, row in enumerate(flat)}
    assert len(lookup) == len(flat), "Flat catalog contains repeated windows"
    return np.array([lookup.get(signature(row), -1) for row in x])


def load_bundle(root, task):
    stem, expected = BUNDLES[task]
    path = root / f"eeg2rep-{stem}.npy"
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    if digest.hexdigest() != expected:
        raise ValueError(f"Unexpected public bundle digest for {path}")
    return np.load(path, allow_pickle=True).item()


def run(root, task, result_dir, *, neuralbench=False, readout_path=None):
    if readout_path is not None and (task != "crowd" or not neuralbench):
        raise ValueError(
            "A stored readout requires the Crowdsourced NeuralBench replay"
        )
    stem, expected = BUNDLES[task]
    data = load_bundle(root, task)
    extra = {"montage.json": ""}
    model = torch.jit.load(str(root / f"{task}.pt"), _extra_files=extra).eval()
    meta = json.loads(extra["montage.json"])
    assert meta["task"] == task
    x_train, y_train = data["All_train_data"], data["All_train_label"]
    x_test, y_test = data["test_data"], data["test_label"]
    assert x_test.shape[1:] == x_train.shape[1:] == (14, 256)
    assert len(y_test) == len(x_test) and len(y_train) == len(x_train)
    if neuralbench:
        from neuralbench.baselines import SklearnBaselineModel
        from replay_scores import compare
        from transfer_probe import fit_readout

        if task == "crowd":
            if readout_path is None:
                pipe = fit_readout(model, x_train, y_train)
            else:
                from sklearn.preprocessing import FunctionTransformer

                with np.load(readout_path) as stored:
                    scaler, classifier = StandardScaler(), LogisticRegression()
                    scaler.mean_, scaler.scale_, scaler.var_ = (
                        stored[k] for k in ("mean", "scale", "var")
                    )
                    classifier.coef_, classifier.intercept_, classifier.classes_ = (
                        stored[k] for k in ("coef", "intercept", "classes")
                    )
                    scaler.n_features_in_ = classifier.n_features_in_ = len(
                        scaler.mean_
                    )
                    target, pred, probability = (
                        stored[k] for k in ("y", "prediction", "probability")
                    )
                np.testing.assert_array_equal(target, y_test)
                pipe = make_pipeline(
                    FunctionTransformer(lambda x: encode(model, x).numpy()),
                    scaler,
                    classifier,
                )
            net = SklearnBaselineModel(pipe, "classifier", 2)
        else:
            net = torch.nn.Sequential(model)
        result, scores = compare(
            net,
            torch.tensor(x_test, dtype=torch.float32),
            torch.tensor(y_test).long(),
            (47, 256),
            score_kind="probabilities" if task == "crowd" else "logits",
        )
        result["predictions_sha256"] = hashlib.sha256(
            scores.argmax(1).numpy().astype("uint8").tobytes()
        ).hexdigest()
        name = f"{task}-neuralbench"
        if readout_path is not None:
            result["original_changed_decisions"] = int(
                (scores.argmax(1).numpy() != pred).sum()
            )
            result["original_max_abs_probability"] = float(
                np.abs(scores[:, 1].numpy() - probability).max()
            )
            name += "-original-readout"
        (result_dir / f"{name}.json").write_text(json.dumps(result, indent=2) + "\n")
        return
    test = encode(model, x_test)
    if task == "crowd":
        score, probability, prediction = fit_binary_readout(
            encode(model, x_train), y_train, test, y_test
        )
    else:
        score, probability, prediction = score_logits(test, y_test)
    np.savez(
        result_dir / f"{task}-eeg2rep-scores.npz",
        label=y_test,
        probability=probability,
        prediction=prediction,
    )
    report = dict(
        bundle_sha256=expected,
        checkpoint_sha256=meta["sha256"],
        target=stem,
        system=platform.system(),
        machine=platform.machine(),
        torch=torch.__version__,
        sklearn=sklearn.__version__,
        numpy=np.__version__,
        python=platform.python_version(),
        eeg2rep_train_windows=len(y_train),
        eeg2rep_test=score,
    )

    if task in ("stew", "crowd"):
        prefix = "STEW" if task == "stew" else "CrowdSourced"
        folder = root / ("MONSTER-STEW" if task == "stew" else "MONSTER-Crowd")
        flat = np.load(folder / f"{prefix}_X.npy", mmap_mode="r")
        labels = np.load(folder / f"{prefix}_y.npy")
        subjects = np.loadtxt(
            folder / f"{prefix}_subject_id.csv", delimiter=",", dtype=int
        )
        fold = np.loadtxt(folder / "test_indices_fold_0.txt", dtype=int)
        idx = ids_for_windows(np.concatenate((x_train, x_test)), flat)
        matched = idx >= 0
        known_y = np.concatenate((y_train, y_test))
        s = idx[len(y_train) :]
        report["waveform_match"] = {
            "matched": int(matched.sum()),
            "old_total": len(idx),
            "flat_total": len(flat),
            "unique_matches": int(np.unique(idx[matched]).size),
            "equal_labels": int((known_y[matched] == labels[idx[matched]]).sum()),
            "test_subject_counts_on_matches": dict(
                sorted(Counter(map(int, subjects[s[s >= 0]])).items())
            ),
            "test_windows_matched": int((s >= 0).sum()),
        }
        held_out = np.unique(subjects[fold])
        train_mask = ~np.isin(subjects, held_out)
        assert np.count_nonzero(~train_mask) == len(fold) == len(np.unique(fold))
        flat_features = encode(model, flat)
        if task == "crowd":
            row, _, _ = fit_binary_readout(
                flat_features[train_mask],
                labels[train_mask],
                flat_features[fold],
                labels[fold],
            )
        else:
            row, _, _ = score_logits(flat_features[fold], labels[fold])
        report["monster_fold_0"] = dict(test_subjects=held_out.tolist(), **row)
        if task == "crowd":
            bundled = np.isin(subjects, [9, 10, 11])
            row, _, _ = fit_binary_readout(
                flat_features[~bundled],
                labels[~bundled],
                flat_features[bundled],
                labels[bundled],
            )
            report["monster_bundled"] = row
        if task == "stew":
            report["monster_by_subject"] = {
                str(sid): score_logits(
                    flat_features[subjects == sid], labels[subjects == sid]
                )[0]
                for sid in np.unique(subjects)
            }
            # The archived test count equals nine complete public participants.
            rows = report["monster_by_subject"].values()
            assert all(
                np.array_equal(np.sum(r["confusion"], axis=1), [297, 297]) for r in rows
            )
            report["minimum_nine_subject_true_positives"] = sum(
                sorted(r["confusion"][1][1] for r in rows)[:9]
            )
        if (
            matched.all()
            and len(np.unique(idx)) == len(flat) == len(idx)
            and (known_y == labels[idx]).all()
        ):
            report["complete_catalog_match"] = True
            torch.testing.assert_close(flat_features[s], test, rtol=2e-5, atol=2e-5)
            assert not set(subjects[s]).intersection(subjects[idx[: len(y_train)]])

    output = result_dir / f"{task}-release.json"
    output.write_text(json.dumps(report, indent=2) + "\n")
    print(output, score, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("task", choices=BUNDLES)
    parser.add_argument("root", type=Path)
    parser.add_argument("results", type=Path)
    parser.add_argument(
        "--original-readout",
        type=Path,
        help="Use the fitted historical Crowdsourced classifier",
    )
    parser.add_argument(
        "--neuralbench",
        action="store_true",
        help="Run NeuralBench's Lightning test loop on the EEG2Rep test EEG",
    )
    args = parser.parse_args()
    args.results.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(2)
    run(
        args.root,
        args.task,
        args.results,
        neuralbench=args.neuralbench,
        readout_path=args.original_readout,
    )
