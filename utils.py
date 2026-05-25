import torch
import numpy as np

from unet.train import get_unet_args
from unet.model import MultiStage_denoise
from segan.model import Generator


def to_channels_length_shape(stem: np.ndarray):
    if not len(stem.shape) == 2:
        raise Exception(f'Stem is supposed to be two dimensional, got an array with shape {stem.shape}')

    return stem if stem.shape[0] <= 2 else stem.T


def to_length_channels_shape(stem: np.ndarray):
    if not len(stem.shape) == 2:
        raise Exception(f'Stem is supposed to be two dimensional, got an array with shape {stem.shape}')

    return stem if stem.shape[1] <= 2 else stem.T


def to_stereo(sound_array: np.ndarray):
    if sound_array.ndim == 1:
        return np.stack([sound_array, sound_array], axis=1)
    elif sound_array.shape[1] == 1:
        return np.repeat(sound_array, 2, axis=1)
    elif sound_array.shape[0] == 1:
        return np.repeat(sound_array, 2, axis=0)

    return sound_array


def to_mono(sound_array: np.ndarray):
    if sound_array.ndim == 1:
        return sound_array
    elif sound_array.shape[0] == 2:
        return np.mean(sound_array, axis=0)
    elif sound_array.shape[1] == 2:
        return np.mean(sound_array, axis=1)

    return sound_array


def get_unet_model(ckpt_path, device):
    unet_args = get_unet_args()

    two_stage_unet = MultiStage_denoise(unet_args=unet_args)
    two_stage_unet.load_state_dict(torch.load(ckpt_path, map_location=device))
    two_stage_unet.to(device)

    return two_stage_unet.eval()


def get_segan_model(ckpt_path, device):
    generator = Generator()
    generator.load_state_dict(torch.load(ckpt_path, map_location=device))
    if torch.cuda.is_available():
        generator.cuda()

    return generator.eval()
