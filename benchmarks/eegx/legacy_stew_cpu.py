"""Run Emotiv's supervised STEW evaluator and trace its released CPU checkpoints."""

import argparse
import hashlib
import json
from contextlib import ExitStack
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd
import torch
from release_replay import recording_windows

RUN = Path("Results_for_Paper/in-domain/STEW/EEG-X")


def restore_pretraining_optimizer(model, config, state):
    from Models.optimizers import get_optimizer

    modules = (
        model.InputEmbedding,
        model.contex_encoder,
        model.Predictor,
        model.Decoder,
    )
    optimizer = get_optimizer("RAdam")(
        [
            {
                "params": [p for module in modules for p in module.parameters()],
                "lr": config["lr"],
            },
            {"params": model.target_encoder.parameters(), "lr": 0.0},
        ]
    )
    optimizer.load_state_dict(state)
    return optimizer


def make_model(run=RUN, weights=None):
    from Models.loss import get_loss_module
    from Models.model_factory import model_factory
    from Models.utils import load_model

    config = json.loads((run / "configuration.json").read_text())
    config.update(
        device="cpu",
        num_labels=2,
        Data_shape=[2, 14, 256],
        optimizer=None,
        loss_module=get_loss_module(),
    )
    weights = weights or run / "checkpoints/model_best.pth"
    if weights == RUN / "checkpoints/model_best.pth":
        assert (
            hashlib.sha256(weights.read_bytes()).hexdigest()
            == "a563691c752cea8a82d48e4353a6a1e1913c64d064f7d254a1b13e6d5f5b081f"
        )
    # The archived constructor hardcodes .cuda() on three coordinate tensors.
    with patch.object(torch.Tensor, "cuda", torch.Tensor.cpu):
        model = load_model(model_factory(config), str(weights)).eval()
    state = torch.load(weights, map_location="cpu")["state_dict"]
    assert model.state_dict().keys() == state.keys()
    assert all(torch.equal(p, state[k]) for k, p in model.state_dict().items())
    return model, config


def test_windows(cache, name, subjects, stride=64):
    signals = np.load(cache / (name + ".npy"), mmap_mode="r")
    x = [recording_windows(signals[s - 1, c], stride) for s in subjects for c in (0, 1)]
    y = np.tile(np.repeat([0, 1], len(x[0])), len(subjects))
    return np.concatenate(x), y


def evaluate(model, config, x, y):
    # Importing distutils.version explicitly is necessary for Torch 1.9.1's TensorBoard import.
    import distutils.version  # noqa: F401

    from experiments.Supervise import SupervisedTrainer
    from tools.utils import dataset_class
    from torch.utils.data import DataLoader

    order = torch.randperm(
        len(y), generator=torch.Generator().manual_seed(config["seed"])
    )
    loader = DataLoader(
        dataset_class(x, y, config),
        batch_size=config["batch_size"],
        sampler=order.tolist(),
    )
    outputs = []
    with (
        torch.no_grad(),
        model.register_forward_hook(lambda m, i, out: outputs.append(out.numpy())),
    ):
        metrics, detail = SupervisedTrainer(
            model, loader, config, console=False
        ).evaluate()
    logits = np.concatenate(outputs)[order.argsort().numpy()]
    pred = logits.argmax(1)
    matrix = np.bincount(y * 2 + pred, minlength=4).reshape(2, 2)
    np.testing.assert_array_equal(detail["ConfMatrix"], matrix)
    np.testing.assert_allclose(metrics["accuracy"], (pred == y).mean())
    return dict(
        windows=len(y),
        confusion=matrix.tolist(),
        **{
            k: float(metrics[k])
            for k in ("accuracy", "loss", "precision", "AUROC", "AUPRC")
        },
    ), logits


def stages(model, x):
    out = {}

    def capture(name):
        def record(module, inputs, outputs):
            out[name] = outputs.detach().numpy().copy()

        return record

    with ExitStack() as stack:
        stack.enter_context(torch.no_grad())
        for name, module in [
            ("tokenizer", model.InputEmbedding),
            ("projection_norm", model.Norm),
            ("spatiotemporal_tokens", model.Norm2),
            *[(f"block_{i + 1}", m) for i, m in enumerate(model.contex_encoder.TRMs)],
            ("logits", model.predict_head),
        ]:
            stack.enter_context(module.register_forward_hook(capture(name)))

        def pooled(module, inputs):
            out["pooled"] = inputs[0].detach().numpy().copy()

        stack.enter_context(model.predict_head.register_forward_pre_hook(pooled))
        model(torch.from_numpy(x))
    return out


def channel_orders():
    native = "AF3 F7 F3 FC5 T7 P7 O1 O2 P8 T8 FC6 F4 F8 AF4".split()
    csv = pd.read_csv("notebooks/electrode_positions.csv")
    authored = [name for name in csv.label if name in native]
    assert set(authored) == set(native)
    return native, authored


def position_control(model, config, x, y, logits):
    native, authored = channel_orders()
    perm = [authored.index(n) for n in native]
    positions = model.LocationEncoding
    table = positions.epoch14_electrode_embeddings
    with patch.object(positions, "epoch14_electrode_embeddings", table[perm]):
        physical, corrected = evaluate(model, config, x, y)
        # Permuting both inputs and position rows preserves global pooling.
        with torch.no_grad():
            paired = model(torch.from_numpy(x[:16, perm])).numpy()
        np.testing.assert_allclose(paired, logits[:16], atol=3e-5, rtol=1e-5)
    return dict(
        **physical,
        changed_decisions=int((corrected.argmax(1) != logits.argmax(1)).sum()),
    )


def audit(cache, summary):
    model, config = make_model()
    cohorts = {k: summary["groups"][k] for k in ("source_test", "public_test")}
    native, authored = channel_orders()
    visit = list(
        dict.fromkeys(("public", "fir_0.5_45", "emotiv_30", summary["selected"]))
    )
    results, coordinate = {}, {}
    for name in visit:
        results[name] = {}
        ref = np.load(cache / (name + "-logits.npy")).reshape(48, 594, 2)
        for key, members in cohorts.items():
            x, y = test_windows(cache, name, members)
            observed, logits = evaluate(model, config, x, y)
            expected = ref[np.array(members) - 1].reshape(-1, 2)
            same = np.array_equal(logits.argmax(1), expected.argmax(1))
            error = float(np.abs(logits - expected).max())
            np.testing.assert_allclose(logits, expected, atol=2e-4, rtol=1e-5)
            assert (
                same
                and observed["confusion"] == summary["scores"][name][key]["confusion"]
            )
            results[name][key] = dict(
                **observed,
                export_max_abs_logit=error,
                export_changed_decisions=int(
                    (logits.argmax(1) != expected.argmax(1)).sum()
                ),
            )
            if name in ("emotiv_30", "public"):
                coordinate.setdefault(name, {})[key] = position_control(
                    model, config, x, y, logits
                )
    subjects = cohorts["source_test"]
    x, y = test_windows(cache, "emotiv_30", subjects, 32)
    denser, _ = evaluate(model, config, x, y)
    examples = x[np.linspace(0, len(x) - 1, 36, dtype=int)].copy()
    np.savez(cache / "stage-reference.npz", x=examples, **stages(model, examples))
    return dict(
        torch=torch.__version__,
        checkpoint_sha256=hashlib.sha256(
            (RUN / "checkpoints/model_best.pth").read_bytes()
        ).hexdigest(),
        scored=results,
        november_default_stride=denser,
        native_channel_order=native,
        position_table_order=authored,
        physical_position_control=coordinate,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("cache", "summary", "output"):
        parser.add_argument(key, type=Path)
    args = parser.parse_args()
    torch.set_num_threads(2)
    args.output.write_text(
        json.dumps(audit(args.cache, json.loads(args.summary.read_text())), indent=2)
        + "\n"
    )
