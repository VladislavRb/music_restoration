import os
import librosa
import numpy as np
import soundfile as sf
from tqdm import tqdm

from assembler import Assembler
from ensemble.enums.stem import Stem
from dataset.enums.spoil_strategy import SpoilStrategy
from dataset.utils.dataset_creation_toolbox import DatasetCreationToolbox


class MoisesDBDataset:
    TARGET_FORMAT = '.wav'
    TARGET_SAMPLE_RATE = 44100
    MAX_STEM_COMBINATIONS = 5

    @staticmethod
    def migrate_data(dataset_path: str, toolbox: DatasetCreationToolbox):
        print('Processing MoisesDB')
        for original_stems, track_guid, sample_rate in MoisesDBDataset.load_tracks(dataset_path):
            spoil_strategy = toolbox.get_spoil_strategy()
            match spoil_strategy:
                case SpoilStrategy.SpoilTrackThenSplit:
                    vdbo_stems = MoisesDBDataset._to_vdbo_stems(original_stems)
                    if not MoisesDBDataset._are_all_stems_present(vdbo_stems, track_guid):
                        continue

                    mix = MoisesDBDataset._to_mix(original_stems)
                    toolbox.spoil_track_then_split(mix=mix,
                                                   sr=sample_rate,
                                                   original_stems=vdbo_stems)
                case SpoilStrategy.SpoilStems:
                    for target_stem in Stem:
                        target_stems = [sound_array for stem, sound_array in original_stems if stem == target_stem]
                        for target_stem_indexes in DatasetCreationToolbox.get_stem_index_subsets(len(target_stems), MoisesDBDataset.MAX_STEM_COMBINATIONS):
                            assembled_stem = Assembler.assemble([target_stems[i] for i in target_stem_indexes])

                            toolbox.spoil_single_stem(sr=sample_rate,
                                                      stem=target_stem,
                                                      original_stem=assembled_stem)
                case SpoilStrategy.ClrSpoilTrackThenSplit:
                    vdbo_stems = MoisesDBDataset._to_vdbo_stems(original_stems)
                    if not MoisesDBDataset._are_all_stems_present(vdbo_stems, track_guid):
                        continue

                    mix = MoisesDBDataset._to_mix(original_stems)
                    toolbox.clr_spoil_track_then_split(mix=mix,
                                                       sr=sample_rate,
                                                       original_stems=vdbo_stems)
                case SpoilStrategy.ClrSpoilStems:
                    for target_stem in Stem:
                        target_stems = [sound_array for stem, sound_array in original_stems if stem == target_stem]
                        for target_stem_indexes in DatasetCreationToolbox.get_stem_index_subsets(len(target_stems), MoisesDBDataset.MAX_STEM_COMBINATIONS):
                            assembled_stem = Assembler.assemble([target_stems[i] for i in target_stem_indexes])

                            toolbox.clr_spoil_single_stem(sr=sample_rate,
                                                          stem=target_stem,
                                                          original_stem=assembled_stem)
                case SpoilStrategy.ClrShuffleChunks:
                    vdbo_stems = MoisesDBDataset._to_vdbo_stems(original_stems)

                    toolbox.clr_shuffle_chunks(sr=sample_rate,
                                               original_stems=vdbo_stems)

    @staticmethod
    def load_tracks(dataset_path: str):
        for track_guid in tqdm(os.listdir(dataset_path)):
            track_path = os.path.join(dataset_path, track_guid)
            if not os.path.isdir(track_path):
                continue

            stems: list[tuple[Stem, np.ndarray]] = []
            for stem_name in os.listdir(track_path):
                match stem_name.lower():
                    case Stem.Vocals.value:
                        MoisesDBDataset._fill_stems(track_path, stems, stem_name, Stem.Vocals)
                    case Stem.Bass.value:
                        MoisesDBDataset._fill_stems(track_path, stems, stem_name, Stem.Bass)
                    case Stem.Drums.value:
                        MoisesDBDataset._fill_stems(track_path, stems, stem_name, Stem.Drums)
                    case _:
                        MoisesDBDataset._fill_stems(track_path, stems, stem_name, Stem.Other)

            yield stems, track_guid, MoisesDBDataset.TARGET_SAMPLE_RATE

    @staticmethod
    def _fill_stems(track_path: str, stems: list[tuple[Stem, np.ndarray]], stem_folder_name: str, filled_stem: Stem):
        track_stem_path = os.path.join(track_path, stem_folder_name)
        if os.path.isdir(track_stem_path):
            for track_stem_subdir_path, _, audio_filenames in os.walk(track_stem_path):
                for audio_filename in audio_filenames:
                    if audio_filename.lower().endswith(MoisesDBDataset.TARGET_FORMAT):
                        full_audio_filepath = os.path.join(track_stem_subdir_path, audio_filename)
                        original_stem, original_sr = sf.read(full_audio_filepath, dtype='float32')
                        if not original_sr == MoisesDBDataset.TARGET_SAMPLE_RATE:
                            original_stem = librosa.resample(original_stem,
                                                             orig_sr=original_sr,
                                                             target_sr=MoisesDBDataset.TARGET_SAMPLE_RATE)

                        stems.append((filled_stem, original_stem))

    @staticmethod
    def _to_vdbo_stems(stems: list[tuple[Stem, np.ndarray]]):
        vdbo_stems = {}
        for target_stem in Stem:
            target_stem_sound_arrays = [sound_array for stem, sound_array in stems if stem == target_stem]
            if len(target_stem_sound_arrays) > 0:
                vdbo_stems[target_stem] = Assembler.assemble(target_stem_sound_arrays)

        return vdbo_stems

    @staticmethod
    def _to_mix(stems: list[tuple[Stem, np.ndarray]]):
        return Assembler.assemble([sound_array for stem, sound_array in stems])

    @staticmethod
    def _are_all_stems_present(vdbo_stems: dict[Stem, np.ndarray], track_name):
        for stem in Stem:
            if stem not in vdbo_stems:
                print(f'{stem.value} stem was not found for track {track_name}')
                return False

        return True
