from ensemble.stem_splitter_factory import StemSplitterFactory
from ensemble.enums.stem import Stem


class EnsembleDreamTeam:
    def __init__(self, ss_factory: StemSplitterFactory):
        self.mel_band_roformer_vocals_separator = ss_factory.mel_band_roformer_vocals()
        self.scnet_large_separator = ss_factory.scnet_large()

    def separate(self, mixed_sound_array, sample_rate):
        scnet_large_estimated_stems, _ = self.scnet_large_separator.separate_music_file(mixed_sound_array, sample_rate)
        mel_band_roformer_estimated_vocals_stem = self.mel_band_roformer_vocals_separator.separate_music_file(mixed_sound_array)

        return {
            Stem.Vocals: mel_band_roformer_estimated_vocals_stem[Stem.Vocals.value],
            Stem.Bass: scnet_large_estimated_stems[Stem.Bass.value],
            Stem.Drums: scnet_large_estimated_stems[Stem.Drums.value],
            Stem.Other: scnet_large_estimated_stems[Stem.Other.value]
        }

    def separate_without_vocals(self, mixed_sound_array, sample_rate):
        scnet_large_estimated_stems, _ = self.scnet_large_separator.separate_music_file(mixed_sound_array, sample_rate)

        return {
            Stem.Bass: scnet_large_estimated_stems[Stem.Bass.value],
            Stem.Drums: scnet_large_estimated_stems[Stem.Drums.value],
            Stem.Other: scnet_large_estimated_stems[Stem.Other.value]
        }
