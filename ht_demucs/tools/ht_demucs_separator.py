import torch
from demucs.utils import apply_model


class HTDemucsSeparator:
    def __init__(self, model, device):
        self.model = model
        self.device = device

    # mixed_sound_array is expected to be (ch, length) torch tensor
    def separate_music_file(self, mixed_sound_array, overlap=0.1):
        waveform = mixed_sound_array.T.to(self.device).to(torch.float32)

        ref = waveform.mean()
        std = waveform.std()
        waveform = (waveform - ref) / std

        with torch.no_grad():
            out = apply_model(
                self.model,
                waveform,
                shifts=1,
                split=True,
                overlap=overlap
            )

        out = out * std + ref

        stems = zip(self.model.sources, list(out.cpu().numpy()))
        return {k: v.T for k, v in stems}
