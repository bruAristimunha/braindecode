"""CPU integration and component comparisons against the pinned EEG-X reference."""

import mne
import numpy as np
import pytest
import torch
from adapter import EEGX
from eegx.channel_identity import EMOTIV_EPOC_CHANNEL_NAMES, load_channel_vocabulary
from eegx.model.eegx import EEGXEncoder
from eegx.model.factory import Classifier
from torch import nn

from braindecode import EEGClassifier
from braindecode.functional import sinusoidal_positional_encoding
from braindecode.modules import FeedForwardBlock, MultiHeadAttention, PatchTokenizer


def montage(names):
    return [{"ch_name": name} for name in names]


@pytest.fixture(autouse=True)
def seed():
    torch.manual_seed(241)
    torch.set_num_threads(1)


@pytest.mark.parametrize("samples", [32, 256, 512, 1280])
def test_classification_and_gradients(samples):
    names = EMOTIV_EPOC_CHANNEL_NAMES
    ids = torch.from_numpy(load_channel_vocabulary().resolve_names(names))
    reference = Classifier(EEGXEncoder(), 2).eval()
    model = EEGX(montage(names), 2).eval()
    model.load_state_dict(reference.state_dict(), strict=True)
    x = torch.randn(2, len(ids), samples, requires_grad=True)
    copy = x.detach().clone().requires_grad_(True)

    torch.testing.assert_close(
        model.forward_features(copy),
        reference.encoder.forward_features(x, ids),
        atol=0,
        rtol=0,
    )
    expected = reference(x, ids)
    actual = model(copy)
    torch.testing.assert_close(actual, expected, atol=0, rtol=0)
    upstream = torch.randn_like(expected)
    expected.backward(upstream)
    actual.backward(upstream)
    torch.testing.assert_close(copy.grad, x.grad, atol=0, rtol=0)
    for name, param in model.named_parameters():
        expected_grad = reference.get_parameter(name).grad
        assert expected_grad is not None and torch.isfinite(expected_grad).all()
        torch.testing.assert_close(param.grad, expected_grad, atol=0, rtol=0)


def test_order_alias_and_window_contract():
    reference = EEGX(montage(["T7", "Cz", "F3"]), 2).eval()
    reordered = EEGX(montage(["F3", "T3", "Cz"]), 2).eval()
    reordered.load_state_dict(reference.state_dict(), strict=True)
    x = torch.randn(2, 3, 256)
    torch.testing.assert_close(reordered(x[:, [2, 0, 1]]), reference(x))
    assert not torch.allclose(reference(x), reordered(x))
    with pytest.raises(ValueError, match="patch"):
        reference(x[..., :-1])
    with pytest.raises(ValueError, match="distinct"):
        EEGX(montage(["T3", "T7"]), 2)
    with pytest.raises(ValueError, match="Channels missing"):
        EEGX(montage(["unknown"]), 2)
    with pytest.raises(ValueError, match="128 Hz"):
        EEGX(montage(["Cz"]), 2, sfreq=250)
    with pytest.raises(ValueError, match="nonempty"):
        EEGX([], 2)
    with pytest.raises(ValueError, match="n_outputs"):
        EEGX(montage(["Cz"]), 0)


def test_electrode_coordinate_frame():
    vocabulary = load_channel_vocabulary()
    xyz = np.array([record.position for record in vocabulary.channels])
    ids = torch.tensor([record.index for record in vocabulary.channels])
    embedding = EEGXEncoder().channel_embedding
    width = embedding.weight.shape[1]
    centered = xyz - xyz.mean(axis=0)
    normalized = centered / np.linalg.norm(centered, axis=1).max()
    frequencies = np.geomspace(1, 0.2, width // 6)
    angles = normalized[:, None, :] * frequencies[None, :, None]
    pairs = np.stack([np.sin(angles), np.cos(angles)], axis=-1)
    features = pairs.reshape(len(ids), -1) / np.sqrt(3 * len(frequencies))
    expected = np.pad(features, ((0, 0), (0, width % 6)))
    np.testing.assert_allclose(embedding(ids).numpy(), expected, atol=1e-7)
    with pytest.raises(ValueError, match="reserved"):
        embedding(torch.tensor(vocabulary.reserved_indices[:1]))


def test_shared_tokenizer_and_positions():
    encoder = EEGXEncoder()
    tokenizer = PatchTokenizer(
        32, 256, on_non_divisible="error", output_order="patch_channel"
    )
    x = torch.randn(2, 3, 512)
    ids = torch.tensor([[2, 4, 6], [5, 3, 1]])
    patches = tokenizer(x)
    torch.testing.assert_close(
        patches.flatten(1, 2), encoder.patchify(x), rtol=0, atol=0
    )
    time = sinusoidal_positional_encoding(patches.shape[1], encoder.embed_dim)
    positions = (time[:, None] + encoder.channel_embedding(ids)[:, None]).flatten(1, 2)
    tokens, expected_positions = encoder.tokenize(x, ids)
    torch.testing.assert_close(positions, expected_positions, rtol=0, atol=0)
    spectrum = (
        torch.stft(
            x.flatten(0, 1),
            n_fft=32,
            hop_length=32,
            window=torch.hann_window(32),
            normalized=True,
            center=False,
            return_complex=True,
        )
        .abs()
        .transpose(1, 2)
        .reshape(2, 3, -1, 17)
        .transpose(1, 2)
    )
    features = encoder.raw_projection(patches) + encoder.spectral_projection(spectrum)
    torch.testing.assert_close(encoder.norm(features.flatten(1, 2) + positions), tokens)
    with pytest.raises(ValueError):
        tokenizer(x[..., :-1])


@pytest.mark.parametrize("training", [False, True])
def test_shared_attention_and_mlp(training):
    block = EEGXEncoder().contex_encoder.TRMs[0]
    attention = MultiHeadAttention(64, 8, dropout=0.1)
    attention.q_norm = nn.RMSNorm(8, eps=1e-6, elementwise_affine=False)
    attention.k_norm = nn.RMSNorm(8, eps=1e-6, elementwise_affine=False)
    mlp = FeedForwardBlock(64, expansion=4, drop_p=0, output_drop_p=0.1)
    pairs = [
        (attention.queries, block.attn.linear_layers[0]),
        (attention.keys, block.attn.linear_layers[1]),
        (attention.values, block.attn.linear_layers[2]),
        (attention.projection, block.attn.output_linear),
        (mlp[0], block.ffn.linear1),
        (mlp[3], block.ffn.linear2),
    ]
    for local, original in pairs:
        local.load_state_dict(original.state_dict())
    # Compare the branches directly so tiny residual gains cannot hide an error.
    for module, branch, linear_pairs in [
        (attention, lambda x: block.attn(x, x, x), pairs[:4]),
        (mlp, block.ffn, pairs[4:]),
    ]:
        x = torch.randn(2, 31, 64, requires_grad=True)
        copy = x.detach().clone().requires_grad_(True)
        block.train(training)
        module.train(training)
        rng_state = torch.get_rng_state()
        actual = module(copy)
        torch.set_rng_state(rng_state)
        expected = branch(x)
        torch.testing.assert_close(actual, expected, atol=2e-6, rtol=1e-5)
        upstream = torch.randn_like(actual)
        actual.backward(upstream)
        expected.backward(upstream)
        torch.testing.assert_close(copy.grad, x.grad, atol=2e-6, rtol=1e-5)
        for local, original in linear_pairs:
            for name, param in local.named_parameters():
                torch.testing.assert_close(
                    param.grad, original.get_parameter(name).grad, atol=1e-5, rtol=1e-5
                )


def test_braindecode_fit_predict():
    x = torch.randn(8, 3, 256).numpy()
    y = np.tile([0, 1], 4)
    net = EEGClassifier(
        EEGX,
        module__chs_info=mne.create_info(["F3", "Cz", "P4"], 128, "eeg")["chs"],
        batch_size=4,
        max_epochs=1,
        train_split=None,
        device="cpu",
        verbose=0,
    ).fit(x, y)
    probabilities = net.predict_proba(x)
    assert net.history[-1, "train_batch_count"] == 2
    assert np.isfinite(net.history[-1, "train_loss"])
    assert probabilities.shape == (8, 2)
    np.testing.assert_allclose(probabilities.sum(axis=1), 1, atol=1e-6)
