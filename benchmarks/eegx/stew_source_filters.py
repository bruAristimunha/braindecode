"""Replay the historical STEW preparation and adjust one filter setting at a time."""

import argparse
import json
import pickle
import tempfile
from pathlib import Path
from types import SimpleNamespace

import mne
import numpy as np
import STEW
import torch
from filtering import (
    ab_filter,
    bandpass_filter,
    emotiv_clean,
    iqm_filter,
    limit_slew_rate,
)
from release_replay import encode, reconstruct, recording_windows, score_logits


def source_split():
    # One labelled window per recording suffices to exercise the author's subject shuffle.
    ids = np.repeat(np.arange(1, 49), 2)
    recordings = [np.zeros((14, 256))] * len(ids)
    with tempfile.TemporaryDirectory() as directory:
        args = SimpleNamespace(window_size=256, stride=64, save_path=directory)
        STEW.data_writer(args, recordings, recordings, np.tile([0, 1], 48), ids)
        with (Path(directory) / "STEW.npy").open("rb") as stream:
            data = pickle.load(stream)
    groups = {k: np.unique(data["id_" + k]).tolist() for k in ("train", "val", "test")}
    assert [len(x) for x in groups.values()] == [35, 4, 9]
    assert sorted(sum(groups.values(), [])) == list(range(1, 49))
    return groups


def fir(raw, low=0.5, high=45):
    return mne.filter.filter_data(raw.T, 128, low, high, verbose=False).T


def evaluate(root, native, cache, output):
    cache.mkdir(parents=True, exist_ok=True)
    source = source_split()
    folder = root / "MONSTER-STEW"
    released = np.load(folder / "STEW_X.npy", mmap_mode="r")
    y = np.load(folder / "STEW_y.npy")
    ids = np.loadtxt(folder / "STEW_subject_id.csv", dtype=int)
    public = np.unique(ids[np.loadtxt(folder / "test_indices_fold_0.txt", dtype=int)])
    groups = dict(
        selection=np.setdiff1d(
            np.arange(1, 49), np.union1d(source["test"], public)
        ).tolist(),
        source_test=source["test"],
        public_test=public.tolist(),
    )
    assert len(groups["selection"]) == 29
    raw = np.stack(
        [
            [np.loadtxt(native / f"sub{s:02d}_{suffix}.txt") for suffix in ("lo", "hi")]
            for s in range(1, 49)
        ]
    )
    assert raw.shape == (48, 2, 19200, 14)
    graph = torch.jit.load(str(root / "stew.pt")).eval()
    # Candidates vary documented cutoffs or the source slew limit. Ablations stay diagnostic.
    adjustable = {
        "emotiv_30": emotiv_clean,
        "emotiv_15": lambda x: iqm_filter(ab_filter(limit_slew_rate(x, 15))),
        "emotiv_60": lambda x: iqm_filter(ab_filter(limit_slew_rate(x, 60))),
        "fir_0.5_45": fir,
        "fir_0.25_45": lambda x: fir(x, 0.25, 45),
        "fir_1_45": lambda x: fir(x, 1, 45),
        "fir_0.5_40": lambda x: fir(x, 0.5, 40),
        "fir_0.5_50": lambda x: fir(x, 0.5, 50),
    }
    controls = {
        "public": None,
        "without_slew_clipping": lambda x: iqm_filter(ab_filter(x - x[:1])),
        "without_highpass": lambda x: iqm_filter(limit_slew_rate(x)),
        "without_spatial_reference": lambda x: ab_filter(limit_slew_rate(x)),
        "emotiv_with_bandpass": lambda x: iqm_filter(
            bandpass_filter(ab_filter(limit_slew_rate(x)))
        ),
        "butter_1_40": bandpass_filter,
        "fir_0.5_45_with_spatial_reference": lambda x: iqm_filter(fir(x)),
    }
    np.testing.assert_allclose(
        emotiv_clean(raw[0, 0]),
        iqm_filter(ab_filter(limit_slew_rate(raw[0, 0]))),
        atol=0,
        rtol=0,
    )
    truth = np.tile(np.repeat([0, 1], 297), 48)
    masks = {
        k: np.isin(np.repeat(np.arange(1, 49), 594), members)
        for k, members in groups.items()
    }
    summary = {}
    for name, transform in {**adjustable, **controls}.items():
        signals = np.lib.format.open_memmap(
            cache / (name + ".npy"),
            mode="w+",
            dtype="float32",
            shape=(48, 2, 14, 19200),
        )
        predictions = []
        for index in range(48):
            for label in (0, 1):
                if transform is None:
                    signal = reconstruct(
                        released[(ids == index + 1) & (y == label)], 64
                    )
                else:
                    signal = transform(raw[index, label]).T
                signals[index, label] = signal
                windows = recording_windows(signals[index, label], 64)
                if index == 0 and label == 0:
                    from_writer, _, _ = STEW.Windowed_majority_labeling(
                        signal, label, index + 1, 256, 64
                    )
                    np.testing.assert_array_equal(
                        windows, from_writer.astype("float32")
                    )
                predictions.append(encode(graph, windows))
        scores = torch.cat(predictions)
        np.save(cache / (name + "-logits.npy"), scores.numpy())
        summary[name] = {
            k: score_logits(scores[keep], truth[keep])[0] for k, keep in masks.items()
        }
        print(
            name,
            {k: round(v["balanced_accuracy"], 4) for k, v in summary[name].items()},
            flush=True,
        )
    chosen = max(
        adjustable, key=lambda name: summary[name]["selection"]["balanced_accuracy"]
    )
    previous = json.loads((root / "results/stew-inputs.json").read_text())[
        "condition_labels"
    ]
    for name, key in (
        ("public", "supplied"),
        ("fir_0.5_45", "native_filter_microvolts"),
    ):
        assert summary[name]["public_test"]["confusion"] == previous[key]["confusion"]
    result = dict(
        source_split=source,
        groups=groups,
        adjustable=list(adjustable),
        selected=chosen,
        scores=summary,
    )
    output.write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("root", "native", "cache", "output"):
        parser.add_argument(key, type=Path)
    args = parser.parse_args()
    torch.set_num_threads(2)
    evaluate(args.root, args.native, args.cache, args.output)
