"""Check the authors' archived weights and a batched tokenizer on synthetic CPU input.

Run from the upstream worktree at be72d069 with that directory on PYTHONPATH.
"""

import json
from collections import Counter
from pathlib import Path
from unittest.mock import patch

import torch
from Models.EEG_X import EEG_X
from torch.nn import functional as F


def load_legacy(config_path, checkpoint_path):
    """Load a CPU classifier from its companion config and archived state dict."""
    state = torch.load(checkpoint_path, weights_only=True, map_location="cpu")[
        "state_dict"
    ]
    channels = state["Layer_Norm.weight"].numel()
    samples = state["PositionalEncoding.pe"].shape[1]
    classes = state["predict_head.weight"].shape[0]
    config = json.loads(Path(config_path).read_text())
    config.update(Data_shape=[2, channels, samples], num_labels=classes, device="cpu")
    # The old constructor sends three fixed position tables to CUDA unconditionally.
    with patch.object(torch.Tensor, "cuda", torch.Tensor.cpu):
        model = EEG_X(config).eval()
    model.load_state_dict(state, strict=True)
    return model


def check_tuab_optimizer():
    """Match the saved RAdam state to the archived pretraining parameter groups."""
    run = Path("Checkpoints/TUAB")
    weights = run / "TUAB_Axon.pth"
    model = load_legacy(run / "TUAB_configuration.json", weights)
    checkpoint = torch.load(weights, weights_only=True, map_location="cpu")
    optimizer = checkpoint["optimizer"]
    student, teacher = optimizer["param_groups"]
    state = optimizer["state"]
    modules = [
        model.InputEmbedding,
        model.contex_encoder,
        model.Predictor,
        model.Decoder,
    ]
    parameters = [p for module in modules for p in module.parameters()]
    assert [len(list(m.parameters())) for m in modules] == [2, 72, 36, 2]
    assert set(state) == set(student["params"])
    assert len(teacher["params"]) == len(list(model.target_encoder.parameters())) == 72
    assert teacher["lr"] == 0 and student["lr"] > 0
    for key, parameter in zip(student["params"], parameters, strict=True):
        for name in ("exp_avg", "exp_avg_sq"):
            moment = state[key][name]
            assert moment.shape == parameter.shape and torch.count_nonzero(moment) > 0
    assert {value["step"] for value in state.values()} == {145600}
    assert checkpoint["epoch"] == 100
    print(
        "TUAB_Axon.pth | epoch 100 | 145600 steps | nonzero optimizer moments on "
        "2 tokenizer, 72 encoder, 36 predictor and 2 decoder parameters"
    )


def check(config_path, checkpoint_path):
    model = load_legacy(config_path, checkpoint_path)
    tokenizer = model.InputEmbedding
    projection = tokenizer.patch_embedding.projection

    def batched_spectrum(x):
        frames = x.unfold(-1, tokenizer.n_fft, tokenizer.hope_length)
        return projection(torch.fft.rfft(frames).abs())

    generator = torch.Generator().manual_seed(241)
    channels, samples = model.Decoder.output_size
    x = torch.randn((2, channels, samples), generator=generator, requires_grad=True)
    expected = model(x)
    with patch.object(tokenizer, "forward", batched_spectrum):
        actual = model(x)
    torch.testing.assert_close(actual, expected, atol=2e-5, rtol=1e-5)
    targets = torch.tensor([0, 1])
    inputs = (x, *model.parameters())
    # Reconstruction and teacher parameters receive no gradient from this head.
    gradients = [
        torch.autograd.grad(F.cross_entropy(out, targets), inputs, allow_unused=True)
        for out in (expected, actual)
    ]
    error = 0.0
    used = 0
    for left, right in zip(*gradients, strict=True):
        if left is None:
            assert right is None
            continue
        assert torch.isfinite(left).all()
        torch.testing.assert_close(right, left, atol=2e-5, rtol=1e-4)
        error = max(error, (right - left).abs().max().item())
        used += 1
    assert used > 1 and gradients[0][0].abs().max() > 0
    logit_error = (actual - expected).detach().abs().max().item()
    print(
        f"{checkpoint_path} | {len(model.state_dict())} state entries | {used - 1} parameter "
        f"gradients | max abs logits {logit_error:.3g} | max abs gradients {error:.3g}"
    )


if __name__ == "__main__":
    torch.set_num_threads(1)
    check_tuab_optimizer()
    check("Checkpoints/STEW_configuration.json", "Checkpoints/STEW_Pretrained.pth")
    check(
        "Checkpoints/STEW_64/configuration.json",
        "Checkpoints/STEW_64/ICA_STEW_finetuned_model_last.pth",
    )
    check("Checkpoints/TUAB/TUAB_configuration.json", "Checkpoints/TUAB/model_best.pth")
    for dataset in ("STEW", "DREAMER", "TUEV"):
        run = Path("Results_for_Paper/in-domain") / dataset / "EEG-X"
        ckpts = run / "checkpoints"
        pretrained = torch.load(
            ckpts / f"ICA_{dataset}model_last.pth",
            map_location="cpu",
            weights_only=True,
        )["state_dict"]
        best = torch.load(
            ckpts / "model_best.pth", map_location="cpu", weights_only=True
        )
        final = torch.load(
            ckpts / f"ICA_{dataset}_model_last.pth",
            map_location="cpu",
            weights_only=True,
        )["state_dict"]
        assert pretrained.keys() == final.keys() == best["state_dict"].keys()
        assert all(torch.equal(final[k], v) for k, v in best["state_dict"].items())
        changed = Counter(
            k.split(".")[0]
            for k, v in pretrained.items()
            if not torch.equal(v, final[k])
        )
        assert changed == {"InputEmbedding": 2, "contex_encoder": 72}
        print(
            f"{dataset} | best epoch {best['epoch']} | changed during fine-tuning: {dict(changed)}"
        )
        check(run / "configuration.json", run / "checkpoints/model_best.pth")
