import os
import yaml
import librosa
import numpy as np
import soundfile as sf
from tqdm import tqdm
from ml_collections import ConfigDict

from dataset.utils.dataset_creation_toolbox import DatasetCreationToolbox
from dataset.enums.spoil_strategy import SpoilStrategy
from ensemble.enums.stem import Stem
from assembler import Assembler
from utils import to_stereo


class Slakh2100Dataset:
    TARGET_FORMAT = '.wav'
    TARGET_SAMPLE_RATE = 44100
    MAX_STEM_COMBINATIONS = 3

    @staticmethod
    def migrate_data(dataset_path: str, toolbox: DatasetCreationToolbox):
        print('Processing Slakh2100')
        for original_stems, mix, track_id, sample_rate in Slakh2100Dataset.load_tracks(dataset_path):
            spoil_strategy = toolbox.get_spoil_strategy()
            match spoil_strategy:
                case SpoilStrategy.SpoilTrackThenSplit:
                    dbo_stems = Slakh2100Dataset._to_dbo_stems(original_stems)
                    if not Slakh2100Dataset._are_all_stems_present(dbo_stems, track_id):
                        continue

                    toolbox.spoil_track_then_split_without_vocals(mix=mix,
                                                                  sr=sample_rate,
                                                                  original_stems=dbo_stems)
                case SpoilStrategy.SpoilStems:
                    for target_stem in Stem:
                        if target_stem == Stem.Vocals:
                            continue

                        target_stems = [sound_array for stem, sound_array in original_stems if stem == target_stem]
                        for target_stem_indexes in DatasetCreationToolbox.get_stem_index_subsets(len(target_stems), Slakh2100Dataset.MAX_STEM_COMBINATIONS):
                            assembled_stem = Assembler.assemble([target_stems[i] for i in target_stem_indexes])

                            toolbox.spoil_single_stem(sr=sample_rate,
                                                      stem=target_stem,
                                                      original_stem=assembled_stem)
                case SpoilStrategy.ClrSpoilTrackThenSplit:
                    dbo_stems = Slakh2100Dataset._to_dbo_stems(original_stems)
                    if not Slakh2100Dataset._are_all_stems_present(dbo_stems, track_id):
                        continue

                    toolbox.clr_spoil_track_then_split_without_vocals(mix=mix,
                                                                      sr=sample_rate,
                                                                      original_stems=dbo_stems)
                case SpoilStrategy.ClrSpoilStems:
                    for target_stem in Stem:
                        if target_stem == Stem.Vocals:
                            continue

                        target_stems = [sound_array for stem, sound_array in original_stems if stem == target_stem]
                        for target_stem_indexes in DatasetCreationToolbox.get_stem_index_subsets(len(target_stems), Slakh2100Dataset.MAX_STEM_COMBINATIONS):
                            assembled_stem = Assembler.assemble([target_stems[i] for i in target_stem_indexes])

                            toolbox.clr_spoil_single_stem(sr=sample_rate,
                                                          stem=target_stem,
                                                          original_stem=assembled_stem)
                case SpoilStrategy.ClrShuffleChunks:
                    dbo_stems = Slakh2100Dataset._to_dbo_stems(original_stems)

                    toolbox.clr_shuffle_chunks(sr=sample_rate,
                                               original_stems=dbo_stems)

    @staticmethod
    def load_tracks(dataset_path: str):
        for track_id in tqdm(os.listdir(dataset_path)):
            track_path = os.path.join(dataset_path, track_id)
            if not os.path.isdir(track_path):
                continue

            stems, mix = Slakh2100Dataset._get_track_stem_data(track_path)
            if mix is None:
                continue

            present_stems = [stem_value for stem_value, _ in stems]
            if Stem.Vocals in present_stems or Stem.Bass not in present_stems or Stem.Drums not in present_stems:
                continue

            yield stems, mix, track_id, Slakh2100Dataset.TARGET_SAMPLE_RATE

    @staticmethod
    def _get_track_stem_data(track_path: str):
        with open(os.path.join(track_path, 'metadata.yaml')) as f:
            metadata = ConfigDict(yaml.load(f, Loader=yaml.FullLoader))

        track_stems_folder_path = os.path.join(track_path, 'stems')
        track_mix_path = os.path.join(track_path, 'mix.wav')

        if not os.path.exists(track_mix_path):
            return [], None

        if not os.path.isdir(track_stems_folder_path):
            return [], None

        stems: list[tuple[Stem, np.ndarray]] = []
        mix = Slakh2100Dataset._get_stem_sound_array(track_mix_path)

        for stem_filename in os.listdir(track_stems_folder_path):
            track_stem_path = os.path.join(track_stems_folder_path, stem_filename)
            if os.path.isdir(track_stem_path) or not track_stem_path.endswith(Slakh2100Dataset.TARGET_FORMAT):
                continue

            stem_name = stem_filename[:-len(Slakh2100Dataset.TARGET_FORMAT)]
            if stem_name not in metadata.stems:
                continue

            stem_value = Slakh2100Dataset._get_stem_value(metadata.stems[stem_name].inst_class)
            sound_array = Slakh2100Dataset._get_stem_sound_array(track_stem_path)

            stems.append((stem_value, sound_array))

        return stems, mix

    @staticmethod
    def _get_stem_value(stem_name: str):
        match stem_name.lower():
            case Stem.Vocals.value:
                return Stem.Vocals
            case Stem.Bass.value:
                return Stem.Bass
            case Stem.Drums.value:
                return Stem.Drums
            case _:
                return Stem.Other

    @staticmethod
    def _get_stem_sound_array(track_stem_path: str):
        sound_array, sr = sf.read(track_stem_path, dtype='float32')
        sound_array = to_stereo(sound_array)

        if not sr == Slakh2100Dataset.TARGET_SAMPLE_RATE:
            sound_array = librosa.resample(sound_array, orig_sr=sr, target_sr=Slakh2100Dataset.TARGET_SAMPLE_RATE)

        return sound_array

    @staticmethod
    def _to_dbo_stems(stems: list[tuple[Stem, np.ndarray]]):
        def assemble_stem(target_stem):
            return Assembler.assemble([sound_array for stem, sound_array in stems if stem == target_stem])

        return {stem: assemble_stem(stem) for stem in Stem if not stem == Stem.Vocals}

    @staticmethod
    def _are_all_stems_present(dbo_stems: dict[Stem, np.ndarray], track_name):
        for stem in Stem:
            if stem == Stem.Vocals:
                continue

            if stem not in dbo_stems:
                print(f'{stem.value} stem was not found for track {track_name}')
                return False

        return True
