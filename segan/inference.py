import torch
import numpy as np
from scipy.signal import resample_poly

from utils import to_mono, to_stereo
from segan.model import Generator
from segan.constants import Constants
from segan.data_preprocess import slice_signal
from segan.mr_waveform_dataset import emphasis


def overlap_add(frames, hop_size, window_fn=np.hanning):
    num_frames, frame_length = frames.shape
    total_length = (num_frames - 1) * hop_size + frame_length
    output = np.zeros(total_length, dtype=np.float32)
    norm = np.zeros(total_length, dtype=np.float32)

    window = window_fn(frame_length)

    for i in range(num_frames):
        start = i * hop_size
        end = start + frame_length
        output[start:end] += frames[i] * window
        norm[start:end] += window

    norm[norm == 0] = 1e-8
    output /= norm

    return output


def get_padded_leftover(mix):
    mix_frames = len(mix)

    leftover_start_idx = Constants.SEGMENT_FRAMES + ((mix_frames - Constants.SEGMENT_FRAMES) // Constants.HOP_FRAMES) * Constants.HOP_FRAMES
    sig_frames = mix_frames - leftover_start_idx
    return np.pad(mix[leftover_start_idx:], (0, Constants.SEGMENT_FRAMES - sig_frames)).tolist(), sig_frames


def enhance(mix, model):
    noisy_slices, original_mix_frames = slice_signal(mix, Constants.SEGMENT_FRAMES, Constants.HOP_FRAMES)
    padded_leftover, original_leftover_frames = get_padded_leftover(mix)
    if original_leftover_frames > 0:
        noisy_slices.append(padded_leftover)

    noisy_array = np.stack(noisy_slices)[:, np.newaxis, :]
    emphasized = emphasis(noisy_array, ec=0.95, pre=True)
    noisy_tensor = torch.from_numpy(emphasized).float()
    z = torch.randn((len(noisy_tensor), 1024, 8))

    if torch.cuda.is_available():
        noisy_tensor = noisy_tensor.cuda()
        z = z.cuda()

    with torch.no_grad():
        enhanced = model(noisy_tensor, z).cpu().numpy()

    enhanced = emphasis(enhanced, ec=0.95, pre=False).squeeze(1)

    return overlap_add(enhanced, Constants.HOP_FRAMES)[:original_mix_frames]


def segan_process_stem(sound_array: np.ndarray,
                       sr: int,
                       model: Generator):
    down_sampled_sound_array = resample_poly(sound_array, up=Constants.SAMPLE_RATE, down=sr)
    mono_sound_array = to_mono(down_sampled_sound_array)
    denoised_sound_array = enhance(mono_sound_array, model)
    up_sampled_sound_array = resample_poly(denoised_sound_array, up=sr, down=Constants.SAMPLE_RATE)

    return to_stereo(up_sampled_sound_array)
