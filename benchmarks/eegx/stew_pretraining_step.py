"""Check the November source on eight native training windows and the archived STEW inputs."""

import argparse
import hashlib
import json
import random
import re
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch


def prepare(native, cap, out):
    import mne
    from filtering import emotiv_clean
    from mne_ICA import MNE_ICA

    montage = mne.channels.read_custom_montage(cap)
    with patch.object(mne.channels, "read_custom_montage", return_value=montage):
        cleaner = MNE_ICA("EPOC", sfreq=128)
    signals, targets = [], []
    starts = [512, 4096, 8192, 14336]
    for condition in ("lo", "hi"):
        raw = np.loadtxt(native / f"sub01_{condition}.txt")
        signal = emotiv_clean(raw).T
        target = cleaner.clean_data(signal)
        assert signal.shape == target.shape == (14, 19200) and np.isfinite(target).all()
        for source, rows in ((signal, signals), (target, targets)):
            rows.extend(source[:, start : start + 256] for start in starts)
    np.savez(
        out,
        x=np.asarray(signals, "float32"),
        clean=np.asarray(targets, "float32"),
        y=np.repeat([0, 1], len(starts)),
        start_sample=np.tile(starts, 2),
    )


def check(archive, cache):
    import distutils.version  # noqa: F401  # Torch 1.9.1 TensorBoard.

    import pandas as pd
    from experiments.EEGX_Pretraining import EEGX_SelfSupervised_Trainer
    from legacy_probe_cpu import cpu_to
    from legacy_stew_cpu import restore_pretraining_optimizer
    from Models.EEG_X import EEG_X
    from Models.utils import load_model

    config = json.loads((archive / "configuration.json").read_text())
    seed = config["seed"]
    torch.manual_seed(seed)
    random.seed(seed)
    np.random.seed(seed)
    with np.load(cache / "pretraining-steps-sub01.npz") as rows:
        x, y, target = (torch.from_numpy(rows[k]) for k in ("x", "y", "clean"))
    config.update(
        device="cpu",
        Data_shape=x.shape,
        num_labels=2,
        Input_Embedding="FFT",
        Decoder_layers=0,
        loss_module=torch.nn.CrossEntropyLoss(reduction="none"),
    )
    # The constructor spells the CSV path relative to "fm/EEG-X" and hardcodes CUDA.
    csv = pd.read_csv("notebooks/global_electrode_positions.csv")
    with (
        patch.object(pd, "read_csv", return_value=csv),
        patch.object(torch.Tensor, "cuda", torch.Tensor.cpu),
    ):
        model = EEG_X(config)
    ckpts = archive / "checkpoints"

    def load_weights(checkpoint):
        state = checkpoint["state_dict"]

        def rename(match):
            return "." + ("q_proj", "k_proj", "v_proj")[int(match[1])] + "."

        named = {
            re.sub(r"\.linear_layers\.([012])\.", rename, k): v
            for k, v in state.items()
        }
        assert len(named) == len(state)
        model.load_state_dict(named, strict=True)
        return named

    load_weights(torch.load(ckpts / "model_best.pth", map_location="cpu"))
    model.eval()
    with np.load(cache / "archive-rows.npz") as rows:
        truth = rows["y"]
    test = torch.from_numpy(np.load(cache / "archive-x.npy"))
    reference = np.load(cache / "archive-logits.npy")

    def evaluate():
        with torch.no_grad():
            logits = torch.cat([model(batch) for batch in test.split(64)]).numpy()
        decisions = logits.argmax(1)
        matrix = np.bincount(truth * 2 + decisions, minlength=4).reshape(2, 2)
        return dict(
            confusion=matrix.tolist(),
            accuracy=float((truth == decisions).mean()),
            changed_decisions=int(np.count_nonzero(reference.argmax(1) != decisions)),
            max_abs_logit=float(np.abs(reference - logits).max()),
        )

    november = evaluate()
    fixed_table = torch.from_numpy(np.load(cache / "archive-epoc-positions.npy"))
    with patch.object(
        model.LocationEncoding, "epoc14_electrode_embeddings", fixed_table
    ):
        october_positions = evaluate()
    assert (
        october_positions["changed_decisions"] == 0
        and october_positions["max_abs_logit"] < 2e-5
    )
    weights = ckpts / "ICA_STEWmodel_last.pth"
    saved = torch.load(weights, map_location="cpu")
    named = load_weights(saved)
    optimizer = restore_pretraining_optimizer(model, config, saved["optimizer"])
    config["optimizer"] = optimizer
    excluded = {id(p) for p in model.parameters()} - {
        id(p) for g in optimizer.param_groups for p in g["params"]
    }
    index = torch.arange(len(y))
    with tempfile.TemporaryDirectory() as tmp:
        config.update(output_dir=tmp, tensorboard_dir=tmp)
        trainer = EEGX_SelfSupervised_Trainer(
            model,
            [(x, y, target, index)],
            [(x, y, index)],
            [(x, y, index)],
            config,
            console=False,
        )
        try:
            with patch.object(torch.Tensor, "to", cpu_to(torch.Tensor.to)):
                observed, _ = trainer.train_epoch(4)
        finally:
            trainer.tensorboard_writer.close()
        columns = len((Path(tmp) / "linear_result.txt").read_text().strip().split(","))
    loss = {k: float(v) for k, v in observed.items() if k != "epoch"}
    np.testing.assert_allclose(
        loss["loss"], sum(loss[n] for n in ("align", "std", "cov", "rec")), atol=1e-5
    )
    assert columns == 6 and all(v["step"] == 17473 for v in optimizer.state.values())
    grads = {
        n: p.grad.clone()
        for n, p in model.named_parameters()
        if id(p) in excluded and p.grad is not None
    }
    with tempfile.TemporaryDirectory() as tmp:
        named_path = str(Path(tmp) / "pretraining.pth")
        torch.save(dict(saved, state_dict=named), named_path)
        load_model(model, named_path, optimizer)
        optimizer.zero_grad()
    assert grads and all(
        torch.equal(model.get_parameter(n).grad, g) for n, g in grads.items()
    )
    return dict(
        pretraining_epoch=saved["epoch"],
        strict_state_entries=len(saved["state_dict"]),
        windows=len(y),
        target_sha256=hashlib.sha256(target.numpy().tobytes()).hexdigest(),
        one_batch_losses=loss,
        emitted_probe_log_columns=columns,
        carried_grad_norms={n: float(g.norm()) for n, g in grads.items()},
        october_position_sha256=hashlib.sha256(
            fixed_table.numpy().tobytes()
        ).hexdigest(),
        finetuned_november_positions=november,
        finetuned_october_positions=october_positions,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_subparsers(dest="mode", required=True)
    prep, run = modes.add_parser("prepare"), modes.add_parser("check")
    for name in ("native", "cap", "out"):
        prep.add_argument(name, type=Path)
    for name in ("archive", "cache", "out"):
        run.add_argument(name, type=Path)
    args = parser.parse_args()
    torch.set_num_threads(2)
    if args.mode == "prepare":
        prepare(args.native, args.cap, args.out)
    else:
        # The historical module imports the unused Axon data loader and LoRA trainer at startup.
        unused = {
            "axon.ml": SimpleNamespace(Corpus=None, Dict=None),
            "peft": SimpleNamespace(
                get_peft_model=None, LoraConfig=None, TaskType=None
            ),
        }
        with patch.dict(sys.modules, unused):
            result = check(args.archive, args.cache)
        args.out.write_text(json.dumps(result, indent=2) + "\n")
