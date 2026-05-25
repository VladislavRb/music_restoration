import numpy as np


class ArtificialNoiseRepository:
    @staticmethod
    def white_noise_sound_array(amplitude, noise_shape):
        return np.random.normal(0, amplitude, noise_shape)

    @staticmethod
    def pink_noise_sound_array(amplitude, noise_len):
        num_columns = 16
        random_values = np.random.randn(num_columns, noise_len // num_columns)

        pink_noise = np.cumsum(random_values, axis=0)[-1]
        pink_noise = pink_noise / np.max(np.abs(pink_noise))
        pink_noise = np.interp(np.linspace(0, len(pink_noise), noise_len), np.arange(len(pink_noise)),
                               pink_noise)

        pink_noise = np.stack([pink_noise, pink_noise], axis=1)
        pink_noise *= amplitude

        return pink_noise

    @staticmethod
    def vinyl_noise_sound_array(amplitude, click_density, crackle_density, sr, noise_len):
        clicks = ArtificialNoiseRepository._vinyl_clicks(noise_len,
                                                         density=click_density,
                                                         amplitude=amplitude)
        crackles = ArtificialNoiseRepository._vinyl_crackles(noise_len,
                                                             sr,
                                                             density=crackle_density,
                                                             amplitude=amplitude)
        return clicks + crackles

    @staticmethod
    def tape_noise_sound_array(hum_amplitude, wow_amplitude, volume_variation, sound_array, sr, noise_len):
        tape_hum = ArtificialNoiseRepository._tape_hum(noise_len,
                                                       sr,
                                                       freq=60,
                                                       amplitude=hum_amplitude)
        wow_flutter = ArtificialNoiseRepository._wow_flutter(noise_len,
                                                             sr,
                                                             wow_freq=0.5,
                                                             flutter_freq=5,
                                                             amplitude=wow_amplitude)
        volume_fluctuations = ArtificialNoiseRepository._volume_fluctuations(noise_len,
                                                                             variation_strength=volume_variation)
        return sound_array * volume_fluctuations + tape_hum + wow_flutter

    @staticmethod
    def _vinyl_clicks(audio_length, density=0.005, amplitude=0.1):
        clicks = np.zeros(audio_length)
        num_clicks = int(audio_length * density)

        click_positions = np.random.choice(audio_length, num_clicks, replace=False)
        clicks[click_positions] = np.random.uniform(-amplitude, amplitude, num_clicks)

        return np.stack([clicks, clicks], axis=1)

    @staticmethod
    def _vinyl_crackles(audio_length, sr, density=0.01, amplitude=0.1):
        crackles = np.zeros(audio_length)
        num_crackles = int(audio_length * density)

        crackle_positions = np.random.choice(audio_length, num_crackles, replace=False)
        for pos in crackle_positions:
            decay_length = np.random.randint(sr // 100, sr // 20)
            decay = np.linspace(1, 0, decay_length) * np.random.uniform(-amplitude, amplitude)
            end_pos = min(pos + decay_length, audio_length)
            crackles[pos:end_pos] = decay[:end_pos - pos]

        return np.stack([crackles, crackles], axis=1)

    @staticmethod
    def _tape_hum(audio_length, sr, freq=60, amplitude=0.01):
        t = ArtificialNoiseRepository._generate_timeline(audio_length, sr)
        hum = amplitude * np.sin(2 * np.pi * freq * t)

        return np.stack([hum, hum], axis=1)

    @staticmethod
    def _wow_flutter(audio_length, sr, wow_freq=0.5, flutter_freq=5, amplitude=0.002):
        t = ArtificialNoiseRepository._generate_timeline(audio_length, sr)

        wow = amplitude * np.sin(2 * np.pi * wow_freq * t)
        flutter = amplitude * 0.5 * np.sin(2 * np.pi * flutter_freq * t)
        wow_flutter = wow + flutter

        return np.stack([wow_flutter, wow_flutter], axis=1)

    @staticmethod
    def _volume_fluctuations(audio_length, variation_strength=0.02):
        fluctuation = np.random.uniform(-variation_strength, variation_strength, audio_length)

        return np.stack([fluctuation, fluctuation], axis=1)

    @staticmethod
    def _generate_timeline(audio_length, sr):
        return np.linspace(0, audio_length / sr, audio_length, endpoint=False)
