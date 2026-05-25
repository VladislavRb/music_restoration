import os
import random
import librosa
import numpy as np
import soundfile as sf

from dataset.audio_spoilers.dynamic_audio_spoiler import DynamicAudioSpoiler
from dataset.audio_spoilers.glitches_audio_spoiler import GlitchesAudioSpoiler
from dataset.audio_spoilers.frequency_audio_spoiler import FrequencyAudioSpoiler
from dataset.audio_spoilers.compression_audio_spoiler import CompressionAudioSpoiler
from dataset.audio_spoilers.noise_audio_spoiler import NoiseAudioSpoiler
from dataset.enums.audio_spoiler_type import AudioSpoilerType
from dataset.range_value_selectors import min_selector, max_selector
from utils import to_length_channels_shape, to_stereo


temp_in_filename = 'temp_in.wav'
temp_out_filename = 'temp_out.wav'


class AudioSpoilerWrapper:
    def __init__(self, config, value_selector):
        self.config = config
        self.value_selector = value_selector

    @property
    def noise_methods(self):
        return [
            self._white_noise_wrapper,
            self._pink_noise_wrapper,
            self._electrical_background_noise_wrapper,
            self._office_background_noise_wrapper,
            self._street_background_noise_wrapper,
            self._vinyl_noise_wrapper,
            self._tape_noise_wrapper,
            self._interruptions_wrapper,
            self._reverb_and_phase_wrapper,
            self._remove_frequencies_wrapper,
            self._resonance_peaks_wrapper,
            self._random_volume_fluctuations_wrapper,
            self._clipping_wrapper,
            self._mp3_quality_compression_wrapper,
            self._phone_quality_compression_wrapper
        ]

    def get_noise_method_group(self, audio_spoiler_type: AudioSpoilerType):
        match audio_spoiler_type:
            case AudioSpoilerType.Noise:
                return [
                    self._white_noise_wrapper,
                    self._pink_noise_wrapper,
                    self._electrical_background_noise_wrapper,
                    self._office_background_noise_wrapper,
                    self._street_background_noise_wrapper,
                    self._vinyl_noise_wrapper,
                    self._tape_noise_wrapper
                ]
            case AudioSpoilerType.Glitches:
                return [
                    self._interruptions_wrapper,
                    self._reverb_and_phase_wrapper
                ]
            case AudioSpoilerType.Frequency:
                return [
                    self._remove_frequencies_wrapper,
                    self._resonance_peaks_wrapper
                ]
            case AudioSpoilerType.Dynamic:
                return [
                    self._random_volume_fluctuations_wrapper,
                    self._clipping_wrapper
                ]
            case AudioSpoilerType.Compression:
                return [
                    self._mp3_quality_compression_wrapper,
                    self._phone_quality_compression_wrapper
                ]
            case _:
                raise Exception('Unknown audio spoiler type provided')

    @staticmethod
    def check_extreme_values(config, path_to_audiofile):
        min_asw = AudioSpoilerWrapper(config, min_selector)
        max_asw = AudioSpoilerWrapper(config, max_selector)

        if not os.path.isdir('output'):
            os.mkdir('output')
        min_dir = os.path.join('output', 'min')
        max_dir = os.path.join('output', 'max')
        if not os.path.isdir(min_dir):
            os.mkdir(min_dir)
        if not os.path.isdir(max_dir):
            os.mkdir(max_dir)

        mix, sr = sf.read(path_to_audiofile)

        sf.write(os.path.join(min_dir, 'white_noise.wav'), min_asw._white_noise_wrapper(mix, sr), sr, subtype='FLOAT')
        sf.write(os.path.join(max_dir, 'white_noise.wav'), max_asw._white_noise_wrapper(mix, sr), sr, subtype='FLOAT')

        sf.write(os.path.join(min_dir, 'pink_noise.wav'), min_asw._pink_noise_wrapper(mix, sr), sr, subtype='FLOAT')
        sf.write(os.path.join(max_dir, 'pink_noise.wav'), max_asw._pink_noise_wrapper(mix, sr), sr, subtype='FLOAT')

        sf.write(os.path.join(min_dir, 'electrical_background_noise.wav'), min_asw._electrical_background_noise_wrapper(mix, sr), sr, subtype='FLOAT')
        sf.write(os.path.join(max_dir, 'electrical_background_noise.wav'), max_asw._electrical_background_noise_wrapper(mix, sr), sr, subtype='FLOAT')

        sf.write(os.path.join(min_dir, 'office_background_noise.wav'), min_asw._office_background_noise_wrapper(mix, sr), sr, subtype='FLOAT')
        sf.write(os.path.join(max_dir, 'office_background_noise.wav'), max_asw._office_background_noise_wrapper(mix, sr), sr, subtype='FLOAT')

        sf.write(os.path.join(min_dir, 'street_background_noise.wav'), min_asw._street_background_noise_wrapper(mix, sr), sr, subtype='FLOAT')
        sf.write(os.path.join(max_dir, 'street_background_noise.wav'), max_asw._street_background_noise_wrapper(mix, sr), sr, subtype='FLOAT')

        sf.write(os.path.join(min_dir, 'vinyl_noise.wav'), min_asw._vinyl_noise_wrapper(mix, sr), sr, subtype='FLOAT')
        sf.write(os.path.join(max_dir, 'vinyl_noise.wav'), max_asw._vinyl_noise_wrapper(mix, sr), sr, subtype='FLOAT')

        sf.write(os.path.join(min_dir, 'tape_noise.wav'), min_asw._tape_noise_wrapper(mix, sr), sr, subtype='FLOAT')
        sf.write(os.path.join(max_dir, 'tape_noise.wav'), max_asw._tape_noise_wrapper(mix, sr), sr, subtype='FLOAT')

        sf.write(os.path.join(min_dir, 'interruptions_noise.wav'), min_asw._interruptions_wrapper(mix, sr), sr, subtype='FLOAT')
        sf.write(os.path.join(max_dir, 'interruptions_noise.wav'), max_asw._interruptions_wrapper(mix, sr), sr, subtype='FLOAT')

        sf.write(os.path.join(min_dir, 'reverb_and_phase_noise.wav'), min_asw._reverb_and_phase_wrapper(mix, sr), sr, subtype='FLOAT')
        sf.write(os.path.join(max_dir, 'reverb_and_phase_noise.wav'), max_asw._reverb_and_phase_wrapper(mix, sr), sr, subtype='FLOAT')

        sf.write(os.path.join(min_dir, 'resonance_peaks_noise.wav'), min_asw._resonance_peaks_wrapper(mix, sr), sr, subtype='FLOAT')
        sf.write(os.path.join(max_dir, 'resonance_peaks_noise.wav'), max_asw._resonance_peaks_wrapper(mix, sr), sr, subtype='FLOAT')

        sf.write(os.path.join(min_dir, 'remove_frequencies_noise.wav'), min_asw._remove_frequencies_wrapper(mix, sr), sr, subtype='FLOAT')
        sf.write(os.path.join(max_dir, 'remove_frequencies_noise.wav'), max_asw._remove_frequencies_wrapper(mix, sr), sr, subtype='FLOAT')

        sf.write(os.path.join(min_dir, 'random_volume_fluctuations_noise.wav'), min_asw._random_volume_fluctuations_wrapper(mix, sr), sr, subtype='FLOAT')
        sf.write(os.path.join(max_dir, 'random_volume_fluctuations_noise.wav'), max_asw._random_volume_fluctuations_wrapper(mix, sr), sr, subtype='FLOAT')

        sf.write(os.path.join(min_dir, 'clipping_noise.wav'), min_asw._clipping_wrapper(mix, sr), sr, subtype='FLOAT')
        sf.write(os.path.join(max_dir, 'clipping_noise.wav'), max_asw._clipping_wrapper(mix, sr), sr, subtype='FLOAT')

        sf.write(os.path.join(min_dir, 'mp3_quality_compression_noise.wav'), min_asw._mp3_quality_compression_wrapper(mix, sr), sr, subtype='FLOAT')
        sf.write(os.path.join(max_dir, 'mp3_quality_compression_noise.wav'), max_asw._mp3_quality_compression_wrapper(mix, sr), sr, subtype='FLOAT')

        sf.write(os.path.join(min_dir, 'phone_quality_compression_noise.wav'), min_asw._phone_quality_compression_wrapper(mix, sr), sr, subtype='FLOAT')
        sf.write(os.path.join(max_dir, 'phone_quality_compression_noise.wav'), max_asw._phone_quality_compression_wrapper(mix, sr), sr, subtype='FLOAT')

    def _white_noise_wrapper(self, sound_array, sr):
        amplitude_value = self.value_selector(self.config.noise.white_noise.amplitude)

        return NoiseAudioSpoiler.white_noise(to_length_channels_shape(to_stereo(sound_array)),
                                             sr,
                                             amplitude=amplitude_value)

    def _pink_noise_wrapper(self, sound_array, sr):
        amplitude_value = self.value_selector(self.config.noise.pink_noise.amplitude)

        return NoiseAudioSpoiler.pink_noise(to_length_channels_shape(to_stereo(sound_array)),
                                            sr,
                                            amplitude=amplitude_value)

    def _electrical_background_noise_wrapper(self, sound_array, sr):
        amplitude_value = self.value_selector(self.config.noise.electrical_background_noise.amplitude)

        return NoiseAudioSpoiler.electrical_background_noise(to_length_channels_shape(to_stereo(sound_array)),
                                                             sr,
                                                             noise_amplitude=amplitude_value)

    def _office_background_noise_wrapper(self, sound_array, sr):
        amplitude_value = self.value_selector(self.config.noise.office_background_noise.amplitude)

        return NoiseAudioSpoiler.office_background_noise(to_length_channels_shape(to_stereo(sound_array)),
                                                         sr,
                                                         noise_amplitude=amplitude_value)

    def _street_background_noise_wrapper(self, sound_array, sr):
        amplitude_value = self.value_selector(self.config.noise.street_background_noise.amplitude)

        return NoiseAudioSpoiler.street_background_noise(to_length_channels_shape(to_stereo(sound_array)),
                                                         sr,
                                                         noise_amplitude=amplitude_value)

    def _vinyl_noise_wrapper(self, sound_array, sr):
        click_density_value = self.value_selector(self.config.noise.vinyl_noise.click_density)
        crackle_density_value = self.value_selector(self.config.noise.vinyl_noise.crackle_density)
        amplitude_value = self.value_selector(self.config.noise.vinyl_noise.amplitude)

        return NoiseAudioSpoiler.vinyl_noise(to_length_channels_shape(to_stereo(sound_array)),
                                             sr,
                                             click_density=click_density_value,
                                             crackle_density=crackle_density_value,
                                             noise_amplitude=amplitude_value)

    def _tape_noise_wrapper(self, sound_array, sr):
        hum_amplitude_value = self.value_selector(self.config.noise.tape_noise.hum_amplitude)
        wow_amplitude_value = self.value_selector(self.config.noise.tape_noise.wow_amplitude)
        volume_variation_value = self.value_selector(self.config.noise.tape_noise.volume_variation)

        return NoiseAudioSpoiler.tape_noise(to_length_channels_shape(to_stereo(sound_array)),
                                            sr,
                                            hum_amplitude=hum_amplitude_value,
                                            wow_amplitude=wow_amplitude_value,
                                            volume_variation=volume_variation_value)

    def _interruptions_wrapper(self, sound_array, sr):
        def noise_fn():
            drop_chance_value = self.value_selector(self.config.noise.interruptions.drop_chance)

            GlitchesAudioSpoiler.interruptions(temp_in_filename,
                                               temp_out_filename,
                                               drop_chance=drop_chance_value)
        return self._ffmpeg(sound_array, sr, noise_fn)

    def _reverb_and_phase_wrapper(self, sound_array, sr):
        def noise_fn():
            reverb_gain_value = self.value_selector(self.config.noise.reverb_and_phase.reverb_gain)
            delay_value = self.value_selector(self.config.noise.reverb_and_phase.delay)
            decay_value = self.value_selector(self.config.noise.reverb_and_phase.decay)
            speed_value = self.value_selector(self.config.noise.reverb_and_phase.speed)
            depth_value = self.value_selector(self.config.noise.reverb_and_phase.depth)

            GlitchesAudioSpoiler.reverb_and_phase(temp_in_filename,
                                                  temp_out_filename,
                                                  reverb_gain=reverb_gain_value,
                                                  delay=delay_value,
                                                  decay=decay_value,
                                                  speed=speed_value,
                                                  depth=depth_value)
        return self._ffmpeg(sound_array, sr, noise_fn)

    def _resonance_peaks_wrapper(self, sound_array, sr):
        def noise_fn():
            frequency_peaks_value = random.choice(self.config.noise.resonance_peaks.frequency_peaks)

            FrequencyAudioSpoiler.resonance_peaks(temp_in_filename,
                                                  temp_out_filename,
                                                  frequency_peaks=frequency_peaks_value)
        return self._ffmpeg(sound_array, sr, noise_fn)

    def _remove_frequencies_wrapper(self, sound_array, sr):
        def noise_fn():
            removed_frequencies_value = random.choice(self.config.noise.remove_frequencies.removed_frequencies)

            FrequencyAudioSpoiler.remove_frequencies(temp_in_filename,
                                                     temp_out_filename,
                                                     removed_frequencies=removed_frequencies_value)
        return self._ffmpeg(sound_array, sr, noise_fn)

    def _random_volume_fluctuations_wrapper(self, sound_array, sr):
        def noise_fn():
            min_gain_value = self.value_selector(self.config.noise.random_volume_fluctuations.min_gain)
            max_gain_value = self.value_selector(self.config.noise.random_volume_fluctuations.max_gain)

            DynamicAudioSpoiler.random_volume_fluctuations(temp_in_filename,
                                                           temp_out_filename,
                                                           min_gain=min_gain_value,
                                                           max_gain=max_gain_value)
        return self._ffmpeg(sound_array, sr, noise_fn)

    def _clipping_wrapper(self, sound_array, sr):
        def noise_fn():
            DynamicAudioSpoiler.clipping(temp_in_filename,
                                         temp_out_filename)
        return self._ffmpeg(sound_array, sr, noise_fn)

    def _mp3_quality_compression_wrapper(self, sound_array, sr):
        def noise_fn():
            CompressionAudioSpoiler.mp3_quality_compression(temp_in_filename,
                                                            temp_out_filename)
        return self._ffmpeg(sound_array, sr, noise_fn)

    def _phone_quality_compression_wrapper(self, sound_array, sr):
        def noise_fn():
            CompressionAudioSpoiler.phone_quality_compression(temp_in_filename,
                                                              temp_out_filename)
        return self._ffmpeg(sound_array, sr, noise_fn)

    def _ffmpeg(self, initial_sound_array, sr, noise_fn):
        def rms(x):
            return np.sqrt(np.mean(x ** 2))

        try:
            sound_array = to_length_channels_shape(to_stereo(initial_sound_array))
            original_rms = rms(sound_array)
            sf.write(temp_in_filename, sound_array, sr, subtype='FLOAT')
            noise_fn()
            spoiled_sound_array, new_sr = sf.read(temp_out_filename)
            if not sr == new_sr:
                spoiled_sound_array = librosa.resample(spoiled_sound_array, orig_sr=new_sr, target_sr=sr)

            current_rms = rms(spoiled_sound_array)
            if current_rms > 0:
                gain = original_rms / current_rms
                spoiled_sound_array *= gain

            result_sound_array = to_length_channels_shape(to_stereo(spoiled_sound_array))
            if result_sound_array.shape[0] > sound_array.shape[0]:
                result_sound_array = result_sound_array[:sound_array.shape[0], :]
            if result_sound_array.shape[0] < sound_array.shape[0]:
                pad_width = sound_array.shape[0] - result_sound_array.shape[0]
                result_sound_array = np.pad(result_sound_array, ((0, pad_width), (0, 0)), mode='constant')

            return result_sound_array
        finally:
            if os.path.exists(temp_in_filename):
                os.remove(temp_in_filename)
            if os.path.exists(temp_out_filename):
                os.remove(temp_out_filename)
