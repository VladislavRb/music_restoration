import json
import os

import torch
import musdb
import matplotlib.pyplot as plt
from tqdm import tqdm
from metrics import si_sdr
from ensemble.ensemble_config import EnsembleConfig
from ensemble.stem_splitter_factory import StemSplitterFactory
from ensemble.enums.separator import Separator
from ensemble.enums.stem import Stem


class EnsembleTest:
    @staticmethod
    def run(ensemble_config: EnsembleConfig, dataset_dir: str):
        def update_stem_data(stem_data, results_aggregate, stem_name, separator_name, original_stem, estimated_stem):
            sdr = si_sdr(original_stem, estimated_stem)

            if separator_name.value not in results_aggregate:
                results_aggregate[separator_name.value] = {}

            results_aggregate[separator_name.value][stem_name.value] = sdr

            if stem_data[stem_name.value][0] is None or stem_data[stem_name.value][1] < sdr:
                stem_data[stem_name.value] = (separator_name.value, sdr)

        stem_splitter_factory = StemSplitterFactory(ensemble_config)
        mus = musdb.DB(root=dataset_dir, is_wav=True)

        scnet_separator = stem_splitter_factory.scnet()
        scnet_large_separator = stem_splitter_factory.scnet_large()
        mel_band_roformer_vocals_separator = stem_splitter_factory.mel_band_roformer_vocals()
        bs_roformer_vocals_separator = stem_splitter_factory.bs_roformer_vocals()
        bs_roformer_bass_separator = stem_splitter_factory.bs_roformer_bass()
        bs_roformer_drums_separator = stem_splitter_factory.bs_roformer_drums()
        ht_demucs_separator = stem_splitter_factory.ht_demucs()

        all_results = []
        best_results = []

        for i, track in tqdm(enumerate(mus)):
            mix = track.audio
            sample_rate = track.rate
            stem_to_best_splitter = {stem.value: (None, 0) for stem in Stem}

            original_vocals = track.targets[Stem.Vocals.value].audio
            original_bass = track.targets[Stem.Bass.value].audio
            original_drums = track.targets[Stem.Drums.value].audio
            original_other = track.targets[Stem.Other.value].audio

            separators_results_aggregate = {}

            # SCNet
            try:
                scnet_estimated_stems, _ = scnet_separator.separate_music_file(mix, sample_rate)

                update_stem_data(stem_to_best_splitter, separators_results_aggregate, Stem.Vocals, Separator.SCNet, original_vocals, scnet_estimated_stems[Stem.Vocals.value])
                update_stem_data(stem_to_best_splitter, separators_results_aggregate, Stem.Bass, Separator.SCNet, original_bass, scnet_estimated_stems[Stem.Bass.value])
                update_stem_data(stem_to_best_splitter, separators_results_aggregate, Stem.Drums, Separator.SCNet, original_drums, scnet_estimated_stems[Stem.Drums.value])
                update_stem_data(stem_to_best_splitter, separators_results_aggregate, Stem.Other, Separator.SCNet, original_other, scnet_estimated_stems[Stem.Other.value])
            except:
                EnsembleTest._report_error(Separator.SCNet, i)

            # SCNet Large
            try:
                scnet_large_estimated_stems, _ = scnet_large_separator.separate_music_file(mix, sample_rate)

                update_stem_data(stem_to_best_splitter, separators_results_aggregate, Stem.Vocals, Separator.SCNetLarge, original_vocals, scnet_large_estimated_stems[Stem.Vocals.value])
                update_stem_data(stem_to_best_splitter, separators_results_aggregate, Stem.Bass, Separator.SCNetLarge, original_bass, scnet_large_estimated_stems[Stem.Bass.value])
                update_stem_data(stem_to_best_splitter, separators_results_aggregate, Stem.Drums, Separator.SCNetLarge, original_drums, scnet_large_estimated_stems[Stem.Drums.value])
                update_stem_data(stem_to_best_splitter, separators_results_aggregate, Stem.Other, Separator.SCNetLarge, original_other, scnet_large_estimated_stems[Stem.Other.value])
            except:
                EnsembleTest._report_error(Separator.SCNetLarge, i)

            # Mel Band Roformer Vocals
            try:
                mel_band_roformer_estimated_vocals_stem = mel_band_roformer_vocals_separator.separate_music_file(mix)

                update_stem_data(stem_to_best_splitter, separators_results_aggregate, Stem.Vocals, Separator.MelBandRoformerVocals, original_vocals, mel_band_roformer_estimated_vocals_stem[Stem.Vocals.value])
            except:
                EnsembleTest._report_error(Separator.MelBandRoformerVocals, i)

            # BS Roformer Vocals
            try:
                bs_roformer_estimated_vocals_stems = bs_roformer_vocals_separator.separate_music_file(mix)

                update_stem_data(stem_to_best_splitter, separators_results_aggregate, Stem.Vocals, Separator.BSRoformerVocals, original_vocals, bs_roformer_estimated_vocals_stems[Stem.Vocals.value])
            except:
                EnsembleTest._report_error(Separator.BSRoformerVocals, i)

            # BS Roformer Bass
            try:
                bs_roformer_estimated_bass_stems = bs_roformer_bass_separator.separate_music_file(mix)

                update_stem_data(stem_to_best_splitter, separators_results_aggregate, Stem.Bass, Separator.BSRoformerBass, original_bass, bs_roformer_estimated_bass_stems[Stem.Bass.value])
            except:
                EnsembleTest._report_error(Separator.BSRoformerBass, i)

            # BS Roformer Drums
            try:
                bs_roformer_estimated_drums_stems = bs_roformer_drums_separator.separate_music_file(mix)

                update_stem_data(stem_to_best_splitter, separators_results_aggregate, Stem.Drums, Separator.BSRoformerDrums, original_drums, bs_roformer_estimated_drums_stems[Stem.Drums.value])
            except:
                EnsembleTest._report_error(Separator.BSRoformerDrums, i)

            # HT Demucs
            try:
                ht_demucs_estimated_stems = ht_demucs_separator.separate_music_file(torch.from_numpy(mix))

                update_stem_data(stem_to_best_splitter, separators_results_aggregate, Stem.Vocals, Separator.HTDemucs, original_vocals, ht_demucs_estimated_stems[Stem.Vocals.value])
                update_stem_data(stem_to_best_splitter, separators_results_aggregate, Stem.Bass, Separator.HTDemucs, original_bass, ht_demucs_estimated_stems[Stem.Bass.value])
                update_stem_data(stem_to_best_splitter, separators_results_aggregate, Stem.Drums, Separator.HTDemucs, original_drums, ht_demucs_estimated_stems[Stem.Drums.value])
                update_stem_data(stem_to_best_splitter, separators_results_aggregate, Stem.Other, Separator.HTDemucs, original_other, ht_demucs_estimated_stems[Stem.Other.value])
            except:
                EnsembleTest._report_error(Separator.HTDemucs, i)

            all_results.append(separators_results_aggregate)
            best_results.append(stem_to_best_splitter)

            EnsembleTest._save_json(all_results, ensemble_config.all_results_json_path)
            EnsembleTest._save_json(best_results, ensemble_config.best_results_json_path)

    @staticmethod
    def show_best_results(ensemble_config: EnsembleConfig):
        best_results = EnsembleTest._load_json(ensemble_config.best_results_json_path)

        separator_counter_dict = {separator.value: 0 for separator in Separator}
        vocals_best_results = separator_counter_dict.copy()
        bass_best_results = separator_counter_dict.copy()
        drums_best_results = separator_counter_dict.copy()
        other_best_results = separator_counter_dict.copy()

        for stem_to_best_splitter in best_results:
            best_vocals_separator = str(stem_to_best_splitter[Stem.Vocals.value][0])
            vocals_best_results[best_vocals_separator] += 1

            best_bass_separator = str(stem_to_best_splitter[Stem.Bass.value][0])
            bass_best_results[best_bass_separator] += 1

            best_drums_separator = str(stem_to_best_splitter[Stem.Drums.value][0])
            drums_best_results[best_drums_separator] += 1

            best_other_separator = str(stem_to_best_splitter[Stem.Other.value][0])
            other_best_results[best_other_separator] += 1

        fig, axs = plt.subplots(4, 1, figsize=(18, 13))
        fig.suptitle('Preferred splitters for every stem', fontsize=16)

        datasets = [vocals_best_results, bass_best_results, drums_best_results, other_best_results]
        titles = [Stem.Vocals, Stem.Bass, Stem.Drums, Stem.Other]

        for ax, data, title in zip(axs.flat, datasets, titles):
            ax.bar(data.keys(), data.values())

            legend_labels = [f"{k}: {v}" for k, v in data.items()]
            dummy_lines = [plt.Line2D([0], [0], color='skyblue', lw=10) for _ in legend_labels]
            ax.legend(dummy_lines, legend_labels, loc='center left', bbox_to_anchor=(-0.25, 0.5), frameon=False)

            ax.set_title(title)
            ax.set_ylabel('Best model counter')

        plt.tight_layout(rect=(0, 0.03, 1, 0.95))
        plt.show()

    @staticmethod
    def _save_json(data, path):
        with open(path, 'w', encoding='utf-8') as f:
            json.dump(data, f, indent=4, ensure_ascii=False)

    @staticmethod
    def _load_json(path):
        with open(path, 'r', encoding='utf-8') as f:
            return json.load(f)

    @staticmethod
    def _report_error(separator: Separator, i):
        print(f'Error occurred with {separator.value} at i={i}')


if __name__ == '__main__':
    EnsembleTest.show_best_results(EnsembleConfig(os.getcwd()))
