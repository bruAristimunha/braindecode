"""Run the Emotiv EEG-X main-branch classifier on named Braindecode windows."""

import torch
from eegx.channel_identity import load_channel_vocabulary
from eegx.model.eegx import EEGXEncoder
from eegx.model.factory import Classifier


class EEGX(Classifier):
    """Use one ordered MNE montage for a batch of preprocessed 128 Hz windows."""

    def __init__(self, chs_info, n_outputs, sfreq=128):
        if sfreq != 128:
            raise ValueError("EEG-X expects windows resampled to 128 Hz")
        ids = load_channel_vocabulary().resolve_names(ch["ch_name"] for ch in chs_info)
        if len(ids) == 0 or len(set(ids)) != len(ids):
            raise ValueError("EEG-X requires a nonempty set of distinct electrodes")
        if n_outputs < 1:
            raise ValueError("n_outputs must be positive")
        super().__init__(EEGXEncoder(), n_outputs)
        # A different headset can reuse exactly the same encoder and head weights.
        self.register_buffer("channel_ids", torch.from_numpy(ids), persistent=False)

    def forward_features(self, x):
        return self.encoder.forward_features(x, self.channel_ids)

    def forward(self, x):
        return super().forward(x, self.channel_ids)
