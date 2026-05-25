import numpy as np

from dataset.noise_repositories.external_noise_repository import ExternalNoiseRepository
from dataset.noise_repositories.artificial_noise_repository import ArtificialNoiseRepository

external_noise_repository = ExternalNoiseRepository('dataset/external_noise_audio')


class SoftSpoilerWrapper:
    def __init__(self, config, value_selector):
        self.config = config
        self.value_selector = value_selector

    @property
    def noise_sound_array_methods(self):
        return [
            self._white_noise_sound_array_wrapper,
            self._pink_noise_sound_array_wrapper,
            self._electrical_background_noise_sound_array_wrapper,
            self._office_background_noise_sound_array_wrapper,
            self._street_background_noise_sound_array_wrapper,
            self._vinyl_noise_sound_array_wrapper,
            self._tape_noise_sound_array_wrapper
        ]

    def _white_noise_sound_array_wrapper(self, sound_array, sr):
        amplitude_value = self.value_selector(self.config.noise.white_noise.amplitude)

        return ArtificialNoiseRepository.white_noise_sound_array(amplitude_value, np.shape(sound_array))

    def _pink_noise_sound_array_wrapper(self, sound_array, sr):
        amplitude_value = self.value_selector(self.config.noise.pink_noise.amplitude)

        return ArtificialNoiseRepository.pink_noise_sound_array(amplitude_value, len(sound_array))

    def _electrical_background_noise_sound_array_wrapper(self, sound_array, sr):
        amplitude_value = self.value_selector(self.config.noise.electrical_background_noise.amplitude)

        return ExternalNoiseRepository.adjust_background_noise(external_noise_repository.electrical_noise_sound_array,
                                                               len(sound_array),
                                                               amplitude_value)

    def _office_background_noise_sound_array_wrapper(self, sound_array, sr):
        amplitude_value = self.value_selector(self.config.noise.office_background_noise.amplitude)

        return ExternalNoiseRepository.adjust_background_noise(external_noise_repository.office_noise_sound_array,
                                                               len(sound_array),
                                                               amplitude_value)

    def _street_background_noise_sound_array_wrapper(self, sound_array, sr):
        amplitude_value = self.value_selector(self.config.noise.street_background_noise.amplitude)

        return ExternalNoiseRepository.adjust_background_noise(external_noise_repository.street_noise_sound_array,
                                                               len(sound_array),
                                                               amplitude_value)

    def _vinyl_noise_sound_array_wrapper(self, sound_array, sr):
        click_density_value = self.value_selector(self.config.noise.vinyl_noise.click_density)
        crackle_density_value = self.value_selector(self.config.noise.vinyl_noise.crackle_density)
        amplitude_value = self.value_selector(self.config.noise.vinyl_noise.amplitude)

        return ArtificialNoiseRepository.vinyl_noise_sound_array(amplitude=amplitude_value,
                                                                 click_density=click_density_value,
                                                                 crackle_density=crackle_density_value,
                                                                 sr=sr,
                                                                 noise_len=len(sound_array))

    def _tape_noise_sound_array_wrapper(self, sound_array, sr):
        hum_amplitude_value = self.value_selector(self.config.noise.tape_noise.hum_amplitude)
        wow_amplitude_value = self.value_selector(self.config.noise.tape_noise.wow_amplitude)
        volume_variation_value = self.value_selector(self.config.noise.tape_noise.volume_variation)

        return ArtificialNoiseRepository.tape_noise_sound_array(hum_amplitude=hum_amplitude_value,
                                                                wow_amplitude=wow_amplitude_value,
                                                                volume_variation=volume_variation_value,
                                                                sound_array=sound_array,
                                                                sr=sr,
                                                                noise_len=len(sound_array))
