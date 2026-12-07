"""Test the pinned December Crowdsourced inputs with the historical frozen probe."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from eegx.data.adapters.crowdsourced import Crowdsourced
from eegx.data.prepare import prepared_recordings
from neuralbench.baselines import SklearnBaselineModel
from release_replay import encode, recording_windows, train_binary_readout
from replay_scores import compare
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import FunctionTransformer


def run(root, native_dir, manifest, results_dir):
    matches = json.loads((results_dir / "crowd-matched.json").read_text())
    markers = json.loads((results_dir / "crowd-mechanisms.json").read_text())[
        "native_markers"
    ]
    id_by_stem = {records[0]["recording"]: int(s) for s, records in markers.items()}
    bank = manifest["datasets"]["crowdsourced"]["banks"]["subject_holdout/241"]
    assert id_by_stem.keys() == bank["subjects"].keys()
    x, y, ids = [], [], []
    for values, item in prepared_recordings(Crowdsourced(native_dir), workers=1):
        offsets, targets = np.asarray(item["events"]).T
        windows = recording_windows(values, 1)
        assert ((offsets >= 0) & (offsets < len(windows))).all()
        x.append(windows[offsets])
        y.extend(targets)
        ids.extend([id_by_stem[item["subject"]]] * len(offsets))
    x, y, ids = np.concatenate(x), np.asarray(y), np.asarray(ids)
    splits = {
        k: [id_by_stem[s] for s, part in bank["subjects"].items() if part == k]
        for k in bank["counts"]
    }
    assert {k: int(np.isin(ids, people).sum()) for k, people in splits.items()} == bank[
        "counts"
    ]
    graph = torch.jit.load(str(root / "crowd.pt")).eval()
    features = encode(graph, x)

    def score_training_group(train_subjects, cohorts):
        train = np.isin(ids, train_subjects)
        readout = train_binary_readout(features[train], y[train])
        pipe = make_pipeline(
            FunctionTransformer(lambda batch: encode(graph, np.asarray(batch))), readout
        )
        net = SklearnBaselineModel(pipe, "classifier", 2)
        results = {}
        for name, subjects in cohorts.items():
            held = np.isin(ids, subjects)
            assert not (train & held).any()
            row, scores = compare(
                net,
                torch.from_numpy(x[held]),
                torch.from_numpy(y[held]),
                (47, 256),
                score_kind="probabilities",
            )
            np.testing.assert_array_equal(
                scores.argmax(1), readout.predict(features[held])
            )
            results[name] = dict(test_subjects=subjects, **row)
        return dict(
            train_subjects=train_subjects, train_windows=int(train.sum()), tests=results
        )

    groups = {k: matches["held_out"][k] for k in ("eeg2rep", "monster_bundled")}
    return dict(
        december_manifest_counts=bank["counts"],
        common_training=score_training_group(
            matches["fixed_training"]["eeg2rep"]["train_subjects"], groups
        ),
        december_train_only=score_training_group(
            splits["train"], {"december": splits["test"]}
        ),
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
