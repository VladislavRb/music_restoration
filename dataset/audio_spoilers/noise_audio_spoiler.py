import numpy as np

from dataset.noise_repositories.external_noise_repository import ExternalNoiseRepository
from dataset.noise_repositories.artificial_noise_repository import ArtificialNoiseRepository

external_noise_repository = ExternalNoiseRepository('dataset/external_noise_audio')


class NoiseAudioSpoiler:
    @staticmethod
    def white_noise(sound_array, sr, amplitude=0.02):
        noise = ArtificialNoiseRepository.white_noise_sound_array(amplitude, np.shape(sound_array))
        noisy_sound_array = np.clip(sound_array + noise, -1, 1)

        return noisy_sound_array

    @staticmethod
    def pink_noise(sound_array, sr, amplitude=0.02):
        noise = ArtificialNoiseRepository.pink_noise_sound_array(amplitude, len(sound_array))
        noisy_sound_array = np.clip(sound_array + noise, -1, 1)

        return noisy_sound_array

    @staticmethod
    def electrical_background_noise(sound_array, sr, noise_amplitude=0.05):
        return NoiseAudioSpoiler._background_noise(sound_array,
                                                   external_noise_repository.electrical_noise_sound_array,
                                                   noise_amplitude)

    @staticmethod
    def office_background_noise(sound_array, sr, noise_amplitude=0.05):
        return NoiseAudioSpoiler._background_noise(sound_array,
                                                   external_noise_repository.office_noise_sound_array,
                                                   noise_amplitude)

    @staticmethod
    def street_background_noise(sound_array, sr, noise_amplitude=0.05):
        return NoiseAudioSpoiler._background_noise(sound_array,
                                                   external_noise_repository.street_noise_sound_array,
                                                   noise_amplitude)

    @staticmethod
    def vinyl_noise(sound_array, sr, click_density=0.005, crackle_density=0.01, noise_amplitude=0.1):
        noise = ArtificialNoiseRepository.vinyl_noise_sound_array(noise_amplitude, click_density, crackle_density, sr, len(sound_array))
        noisy_sound_array = np.clip(sound_array + noise, -1, 1)

        return noisy_sound_array

    @staticmethod
    def tape_noise(sound_array, sr, hum_amplitude=0.01, wow_amplitude=0.002, volume_variation=0.02):
        noise = ArtificialNoiseRepository.tape_noise_sound_array(hum_amplitude, wow_amplitude, volume_variation, sound_array, sr, len(sound_array))
        noisy_sound_array = np.clip(sound_array + noise, -1, 1)

        return noisy_sound_array

    @staticmethod
    def _background_noise(sound_array, background_noise_sound_array, noise_amplitude):
        noise = ExternalNoiseRepository.adjust_background_noise(background_noise_sound_array, len(sound_array), noise_amplitude)
        noisy_sound_array = np.clip(sound_array + noise, -1, 1)

        return noisy_sound_array
