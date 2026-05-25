import os
import numpy as np
import soundfile as sf

from utils import to_length_channels_shape, to_stereo


class ExternalNoiseRepository:
    def __init__(self, noise_dir):
        self._noise_dir = noise_dir
        self._electrical_noise_sound_array = None
        self._office_noise_sound_array = None
        self._street_noise_sound_array = None

    @property
    def electrical_noise_sound_array(self):
        if self._electrical_noise_sound_array is not None:
            return self._electrical_noise_sound_array

        self._electrical_noise_sound_array, _ = sf.read(os.path.join(self._noise_dir, 'electrical_noise.wav'), dtype='float32')
        self._electrical_noise_sound_array = to_length_channels_shape(to_stereo(self._electrical_noise_sound_array))

        return self._electrical_noise_sound_array

    @property
    def office_noise_sound_array(self):
        if self._office_noise_sound_array is not None:
            return self._office_noise_sound_array

        self._office_noise_sound_array, _ = sf.read(os.path.join(self._noise_dir, 'office_noise.wav'), dtype='float32')
        self._office_noise_sound_array = to_length_channels_shape(to_stereo(self._office_noise_sound_array))

        return self._office_noise_sound_array

    @property
    def street_noise_sound_array(self):
        if self._street_noise_sound_array is not None:
            return self._street_noise_sound_array

        self._street_noise_sound_array, _ = sf.read(os.path.join(self._noise_dir, 'street_noise.wav'), dtype='float32')
        self._street_noise_sound_array = to_length_channels_shape(to_stereo(self._street_noise_sound_array))

        return self._street_noise_sound_array

    @staticmethod
    def adjust_background_noise(noise_sound_array, target_length, amplitude):
        noise = np.copy(noise_sound_array)
        if len(noise) > target_length:
            noise = noise[:target_length]

        while len(noise) < target_length:
            noise = np.tile(noise, (2 if len(noise.shape) == 2 else 1, 1))[:target_length]

        return noise * amplitude
