import torch
import numpy as np

from unet.model import MultiStage_denoise
from utils import to_stereo


def unet_process_stem(sound_array: np.ndarray,
                      model: MultiStage_denoise,
                      device: torch.device,
                      chunk_size=132300,
                      use_stage1_output=False):
    mix_frames, channels = sound_array.shape
    if channels > 1:
        sound_array = sound_array.mean(axis=1)

    denoised_chunks = []
    for start in range(0, mix_frames, chunk_size):
        end = min(start + chunk_size, mix_frames)
        sound_array_chunk = torch.tensor(sound_array[start:end], dtype=torch.float32).to(device)

        stft_chunk = torch.stft(
            sound_array_chunk,
            n_fft=1024,
            hop_length=512,
            return_complex=True
        ).to(device)

        spec_input_chunk = torch.stack((stft_chunk.real, stft_chunk.imag), dim=0)
        spec_input_chunk = spec_input_chunk.permute(0, 2, 1).unsqueeze(0)

        with torch.no_grad():
            output_chunk = model(spec_input_chunk)
            if isinstance(output_chunk, tuple):
                output_chunk = output_chunk[1] if use_stage1_output else output_chunk[0]

        real, imag = output_chunk[0, 0], output_chunk[0, 1]
        denoised_chunk = torch.complex(real, imag).permute(1, 0)

        denoised_chunk = torch.istft(
            denoised_chunk,
            n_fft=1024,
            hop_length=512,
            length=end-start
        ).cpu()

        denoised_chunks.append(denoised_chunk)

    denoised_sound_array = torch.cat(denoised_chunks, dim=-1).numpy()
    return to_stereo(denoised_sound_array)
