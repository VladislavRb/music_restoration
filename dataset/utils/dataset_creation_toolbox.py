import os
import random
import numpy as np
import itertools
import soundfile as sf
from ml_collections import ConfigDict

from utils import to_length_channels_shape
from ensemble.enums.stem import Stem
from dataset.enums.audio_spoiler_type import AudioSpoilerType
from dataset.wrappers.audio_spoiler_wrapper import AudioSpoilerWrapper
from dataset.wrappers.soft_spoiler_wrapper import SoftSpoilerWrapper
from ensemble.ensemble_dream_team import EnsembleDreamTeam
from dataset.range_value_selectors import random_selector
from dataset.enums.spoil_strategy import SpoilStrategy


class DatasetCreationToolbox:
    def __init__(self,
                 augmentation_config: ConfigDict,
                 audio_spoiler_wrapper: AudioSpoilerWrapper,
                 soft_spoiler_wrapper: SoftSpoilerWrapper,
                 ensemble_dream_team: EnsembleDreamTeam,
                 dataset_folder_path: str,
                 base_dataset_name: str | None = None,
                 track_counter: int = 1):
        self.augmentation_config = augmentation_config
        self.audio_spoiler_wrapper = audio_spoiler_wrapper
        self.soft_spoiler_wrapper = soft_spoiler_wrapper
        self.ensemble_dream_team = ensemble_dream_team
        self.base_dataset_name = base_dataset_name

        def create_dataset_folder(folder_path):
            if not os.path.exists(folder_path):
                os.mkdir(folder_path)

            return folder_path

        create_dataset_folder(dataset_folder_path)
        for stem in Stem:
            create_dataset_folder(os.path.join(dataset_folder_path, stem.value))

        self.dataset_info = {stem: {
            'clean_path': create_dataset_folder(os.path.join(dataset_folder_path, stem.value, 'clean')),
            'noisy_path': create_dataset_folder(os.path.join(dataset_folder_path, stem.value, 'noisy')),
            'counter': track_counter
        } for stem in Stem}

    def spoil_track_then_split(self,
                               mix,
                               sr,
                               original_stems):
        spoiled_mix = self.get_stts_spoiled_mix(mix, sr, is_clr=False)
        spoiled_stems = self.ensemble_dream_team.separate(spoiled_mix, sr)

        for stem in Stem:
            self._update_stem_datasets(stem=stem,
                                       spoiled_stem=spoiled_stems[stem],
                                       original_stem=original_stems[stem],
                                       sr=sr)

    def spoil_track_then_split_without_vocals(self,
                                              mix,
                                              sr,
                                              original_stems):
        spoiled_mix = self.get_stts_spoiled_mix(mix, sr, is_clr=False)
        spoiled_stems = self.ensemble_dream_team.separate_without_vocals(spoiled_mix, sr)

        for stem in Stem:
            if stem == Stem.Vocals:
                continue

            self._update_stem_datasets(stem=stem,
                                       spoiled_stem=spoiled_stems[stem],
                                       original_stem=original_stems[stem],
                                       sr=sr)

    def spoil_stems(self,
                    sr,
                    original_stems):
        for stem, original_stem in original_stems.items():
            self.spoil_single_stem(sr=sr,
                                   stem=stem,
                                   original_stem=original_stem)

    def spoil_single_stem(self,
                          sr,
                          stem,
                          original_stem):
        noise_fn_list = self._get_noise_functions()
        spoiled_stem = self._apply_noises_consequently(original_stem, sr, noise_fn_list)

        self._update_stem_datasets(stem=stem,
                                   spoiled_stem=spoiled_stem,
                                   original_stem=original_stem,
                                   sr=sr)

    def clr_spoil_track_then_split(self,
                                   mix,
                                   sr,
                                   original_stems):
        spoiled_mix = self.get_stts_spoiled_mix(mix, sr, is_clr=True)
        spoiled_stems = self.ensemble_dream_team.separate(spoiled_mix, sr)

        for stem in Stem:
            self._update_stem_datasets(stem=stem,
                                       spoiled_stem=spoiled_stems[stem],
                                       original_stem=original_stems[stem],
                                       sr=sr)

    def clr_spoil_track_then_split_without_vocals(self,
                                                  mix,
                                                  sr,
                                                  original_stems):
        spoiled_mix = self.get_stts_spoiled_mix(mix, sr, is_clr=True)
        spoiled_stems = self.ensemble_dream_team.separate_without_vocals(spoiled_mix, sr)

        for stem in Stem:
            if stem == Stem.Vocals:
                continue

            self._update_stem_datasets(stem=stem,
                                       spoiled_stem=spoiled_stems[stem],
                                       original_stem=original_stems[stem],
                                       sr=sr)

    def clr_spoil_stems(self,
                        sr,
                        original_stems):
        for stem, original_stem in original_stems.items():
            self.clr_spoil_single_stem(sr=sr,
                                       stem=stem,
                                       original_stem=original_stem)

    def clr_spoil_single_stem(self,
                              sr,
                              stem,
                              original_stem):
        noise_fn_list = self._get_noise_functions()

        spoiled_stem = self._apply_clr(original_stem, sr, noise_fn_list)
        self._update_stem_datasets(stem=stem,
                                   spoiled_stem=spoiled_stem,
                                   original_stem=original_stem,
                                   sr=sr)

    def clr_shuffle_chunks(self,
                           sr,
                           original_stems):
        for stem, original_stem in original_stems.items():
            shuffled_stem = self._shuffle_chunks(original_stem, sr)

            self._update_stem_datasets(stem=stem,
                                       spoiled_stem=shuffled_stem,
                                       original_stem=original_stem,
                                       sr=sr)

    def get_spoil_strategy(self):
        noise_strategy = self.augmentation_config.strategy
        decision_point = random.random()

        method_prob = noise_strategy.spoil_track_then_split_prob
        if decision_point < method_prob:
            return SpoilStrategy.SpoilTrackThenSplit

        method_prob += noise_strategy.spoil_stems_prob
        if decision_point < method_prob:
            return SpoilStrategy.SpoilStems

        method_prob += noise_strategy.clr_spoil_track_then_split_prob
        if decision_point < method_prob:
            return SpoilStrategy.ClrSpoilTrackThenSplit

        method_prob += noise_strategy.clr_spoil_stems_prob
        if decision_point < method_prob:
            return SpoilStrategy.ClrSpoilStems

        return SpoilStrategy.ClrShuffleChunks

    def get_stts_spoiled_mix(self, mix, sr, is_clr):
        safe_stts_prob = self.augmentation_config.strategy.safe_spoil_track_then_split_prob
        is_safe_stts = random.random() < safe_stts_prob

        if is_clr:
            if is_safe_stts:
                safe_noise_sound_array_fn_list = self._get_safe_noise_sound_array_functions()
                return self._apply_safe_clr(mix, sr, safe_noise_sound_array_fn_list)
            else:
                noise_fn_list = self._get_noise_functions()
                return self._apply_clr(mix, sr, noise_fn_list)
        else:
            if is_safe_stts:
                safe_noise_sound_array_fn_list = self._get_safe_noise_sound_array_functions()
                return self._apply_safe_noise_sound_arrays(mix, sr, safe_noise_sound_array_fn_list)
            else:
                noise_fn_list = self._get_noise_functions()
                return self._apply_noises_consequently(mix, sr, noise_fn_list)

    def _get_n_chunks(self, mix, sr):
        duration_in_seconds = max(mix.shape) / sr

        if duration_in_seconds < self.augmentation_config.strategy.small_track_duration:
            return int(random_selector(self.augmentation_config.strategy.small_track_n_chunks))

        if duration_in_seconds < self.augmentation_config.strategy.medium_track_duration:
            return int(random_selector(self.augmentation_config.strategy.medium_track_n_chunks))

        return int(random_selector(self.augmentation_config.strategy.large_track_n_chunks))

    def _get_noise_functions(self):
        unique_fn_prob = random.random() < self.augmentation_config.strategy.unique_noises_prob
        noise_n_probs = self.augmentation_config.strategy.noise_n_probs
        noise_fn_n = np.random.choice(noise_n_probs, p=[noise_p['prob'] for noise_p in noise_n_probs])['n']

        if unique_fn_prob:
            spoiler_types = np.random.choice(list(AudioSpoilerType), size=noise_fn_n, replace=False)
            return [np.random.choice(self.audio_spoiler_wrapper.get_noise_method_group(ast)) for ast in spoiler_types]

        return np.random.choice(self.audio_spoiler_wrapper.noise_methods, size=noise_fn_n, replace=False)

    def _get_safe_noise_sound_array_functions(self):
        noise_n_probs = self.augmentation_config.strategy.noise_n_probs
        noise_fn_n = np.random.choice(noise_n_probs, p=[noise_p['prob'] for noise_p in noise_n_probs])['n']

        return np.random.choice(self.soft_spoiler_wrapper.noise_sound_array_methods, size=noise_fn_n, replace=False)

    def _apply_safe_noise_sound_arrays(self,
                                       mix,
                                       sr,
                                       safe_noise_sound_array_fn_list):
        mix_c = self.augmentation_config.strategy.safe_spoil.mix_c
        noise_c = self.augmentation_config.strategy.safe_spoil.noise_c

        noise = sum([nfn(mix, sr) for nfn in safe_noise_sound_array_fn_list])
        spoiled_mix = mix * mix_c + noise * noise_c

        return np.clip(spoiled_mix, -1, 1)

    def _apply_clr(self,
                   mix,
                   sr,
                   noise_fn_list):
        n_chunks = self._get_n_chunks(mix, sr)

        spoiled_mix = np.copy(to_length_channels_shape(mix))
        mix_length = spoiled_mix.shape[0]
        chunk_size = mix_length // n_chunks + 1
        chunk_start_position = 0

        for _ in range(n_chunks):
            chunk_end_position = min(chunk_start_position + chunk_size, mix_length)
            chunk = spoiled_mix[chunk_start_position:chunk_end_position, :]

            noise_fn = random.choice(noise_fn_list)
            spoiled_chunk = noise_fn(chunk, sr)
            spoiled_mix[chunk_start_position:chunk_end_position, :] = spoiled_chunk

            chunk_start_position += chunk_size

        return spoiled_mix

    def _apply_safe_clr(self,
                        mix,
                        sr,
                        safe_noise_sound_array_fn_list):
        n_chunks = self._get_n_chunks(mix, sr)

        spoiled_mix = np.copy(to_length_channels_shape(mix))
        mix_length = spoiled_mix.shape[0]
        chunk_size = mix_length // n_chunks + 1
        chunk_start_position = 0

        for _ in range(n_chunks):
            chunk_end_position = min(chunk_start_position + chunk_size, mix_length)
            chunk = spoiled_mix[chunk_start_position:chunk_end_position, :]

            noise_fn = random.choice(safe_noise_sound_array_fn_list)
            spoiled_chunk = self._apply_safe_noise_sound_arrays(chunk, sr, [noise_fn])
            spoiled_mix[chunk_start_position:chunk_end_position, :] = spoiled_chunk

            chunk_start_position += chunk_size

        return spoiled_mix

    def _apply_noises_consequently(self, mix, sr, noise_fn_list):
        spoiled_mix = np.copy(mix)
        for noise_fn in noise_fn_list:
            spoiled_mix = noise_fn(spoiled_mix, sr)

        return spoiled_mix

    def _update_stem_datasets(self,
                              stem: Stem,
                              spoiled_stem: np.ndarray,
                              original_stem: np.ndarray,
                              sr: int):
        record_counter = self.dataset_info[stem]['counter']
        track_name = f'track{"" if self.base_dataset_name is None else "_" + self.base_dataset_name}_{record_counter}.wav'
        spoiled_stem_filepath = os.path.join(self.dataset_info[stem]['noisy_path'], track_name)
        original_stem_filepath = os.path.join(self.dataset_info[stem]['clean_path'], track_name)

        sf.write(spoiled_stem_filepath, to_length_channels_shape(spoiled_stem), sr, subtype='FLOAT')
        sf.write(original_stem_filepath, to_length_channels_shape(original_stem), sr, subtype='FLOAT')

        self.dataset_info[stem]['counter'] += 1

    def _shuffle_chunks(self, mix, sr):
        n_chunks = self._get_n_chunks(mix, sr)

        reshaped_mix = to_length_channels_shape(mix)
        mix_length, n_channels = reshaped_mix.shape

        shuffled_mix = np.empty(shape=(0, n_channels))
        chunk_size = mix_length // n_chunks + 1
        chunk_indexes = list(range(n_chunks))
        random.shuffle(chunk_indexes)
        shuffled_positions = [(ci * chunk_size, min((ci + 1) * chunk_size, mix_length)) for ci in chunk_indexes]

        for shuffled_start_position, shuffled_end_position in shuffled_positions:
            shuffled_mix = np.vstack((shuffled_mix, reshaped_mix[shuffled_start_position:shuffled_end_position, :]))

        return shuffled_mix

    @staticmethod
    def get_stem_index_subsets(n, max_combinations):
        if n == 0:
            return []

        arr = list(range(n))
        subsets = []
        for i in range(1, n + 1):
            i_combos = itertools.combinations(arr, i)
            subsets.extend(i_combos)

        if len(subsets) < max_combinations:
            return subsets

        return random.sample(subsets, max_combinations)
