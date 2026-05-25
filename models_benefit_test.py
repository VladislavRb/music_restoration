import os
import json
import musdb
import shutil
import argparse
import numpy as np
import matplotlib.pyplot as plt
from tqdm import tqdm

from metrics import si_sdr
from dataset.mr_dataset_factory import MRDatasetFactory
from dataset.range_value_selectors import max_selector
from ensemble.ensemble_config import EnsembleConfig
from ensemble.ensemble_dream_team import EnsembleDreamTeam
from ensemble.stem_splitter_factory import StemSplitterFactory
from ensemble.enums.stem import Stem
from assembler import Assembler
from unet.train import get_device
from unet.inference import unet_process_stem
from segan.inference import segan_process_stem
from utils import get_unet_model, get_segan_model


results_dump_file = 'saved_results/benefit_test_results.json'


def run_benefit_test(augmentation_config_path,
                     dataset_config_path,
                     vocals_segan_checkpoint_path,
                     bass_unet_checkpoint_path,
                     drums_unet_checkpoint_path,
                     other_unet_checkpoint_path,
                     top_best_n):
    ensemble_dream_team = EnsembleDreamTeam(StemSplitterFactory(EnsembleConfig(os.getcwd())))
    mr_dataset_factory = MRDatasetFactory(
        augmentation_config_path=augmentation_config_path,
        dataset_config_path=dataset_config_path,
        ensemble_dream_team=ensemble_dream_team,
        selector=max_selector)

    toolbox = mr_dataset_factory.create_toolbox('temp', '')
    shutil.rmtree('temp')

    device = get_device()

    vocals_segan = get_segan_model(vocals_segan_checkpoint_path, device)
    bass_unet = get_unet_model(bass_unet_checkpoint_path, device)
    drums_unet = get_unet_model(drums_unet_checkpoint_path, device)
    other_unet = get_unet_model(other_unet_checkpoint_path, device)

    original_two_stage_unet = get_unet_model('unet/checkpoint_denoiser', device)

    mus = musdb.DB(root=mr_dataset_factory.dataset_config.musdb, is_wav=True)
    results = []

    for i, track in tqdm(enumerate(mus)):
        try:
            clean_mix = track.audio
            sample_rate = track.rate
            noisy_mix = toolbox.get_stts_spoiled_mix(clean_mix, sample_rate, is_clr=False)
            noisy_stems = ensemble_dream_team.separate(noisy_mix, sample_rate)

            noisy_vocals = noisy_stems[Stem.Vocals]
            noisy_bass = noisy_stems[Stem.Bass]
            noisy_drums = noisy_stems[Stem.Drums]
            noisy_other = noisy_stems[Stem.Other]

            denoised_vocals = segan_process_stem(noisy_vocals, sample_rate, vocals_segan)
            denoised_bass = unet_process_stem(noisy_bass, bass_unet, device)
            denoised_drums = unet_process_stem(noisy_drums, drums_unet, device)
            denoised_other = unet_process_stem(noisy_other, other_unet, device)

            denoised_track_by_original_unet = unet_process_stem(noisy_mix, original_two_stage_unet, device)
            original_unet_si_sdr = si_sdr(clean_mix, denoised_track_by_original_unet)

            metric_flags = []

            for use_denoised_vocals in [1, 0]:
                for use_denoised_bass in [1, 0]:
                    for use_denoised_drums in [1, 0]:
                        for use_denoised_other in [1, 0]:
                            denoised_mix = Assembler.assemble([
                                denoised_vocals if use_denoised_vocals == 1 else noisy_vocals,
                                denoised_bass if use_denoised_bass == 1 else noisy_bass,
                                denoised_drums if use_denoised_drums == 1 else noisy_drums,
                                denoised_other if use_denoised_other == 1 else noisy_other
                            ])
                            si_sdr_value = si_sdr(clean_mix, denoised_mix)
                            metric_flags.append([
                                use_denoised_vocals,
                                use_denoised_bass,
                                use_denoised_drums,
                                use_denoised_other,
                                si_sdr_value,
                                original_unet_si_sdr
                            ])

            best_si_sdr_results = sorted(metric_flags, key=lambda x: x[-2], reverse=True)[:top_best_n]
            results += best_si_sdr_results
            with open(results_dump_file, 'w') as f:
                json.dump(results, f, indent=2)
        except:
            print(f'Skipped track {i}')
            continue


def show_benefit_test_results(top_best_n):
    def plot_model_benefit_rate():
        fig, axs = plt.subplots(2, 2, figsize=(12, 8))
        fig.suptitle('How often did models benefit?', fontsize=16)

        benefit_counters = [np.array([x[i] for x in results]) for i, _ in enumerate(Stem)]
        titles = [Stem.Vocals, Stem.Bass, Stem.Drums, Stem.Other]

        for ax, data, title in zip(axs.flat, benefit_counters, titles):
            ax.bar(['No benefit', 'Benefit'], [np.sum(data == 0), np.sum(data == 1)])
            ax.set_title(title)
            ax.set_ylabel('Benefit counter')

        plt.tight_layout(rect=(0, 0.03, 1, 0.95))
        plt.show()

    def plot_restoration_performance():
        fig, axs = plt.subplots(1, 2, figsize=(12, 4))
        fig.suptitle('SI-SDR comparison', fontsize=16)

        si_sdrs = [
            [x[-2] for x in results[0::top_best_n]],
            [x[-1] for x in results[0::top_best_n]]
        ]
        titles = ['Proposed approach', 'Original 2-stage U-Net']

        for ax, data, title in zip(axs.flat, si_sdrs, titles):
            ax.boxplot(data)
            ax.set_title(title)
            ax.set_ylabel('SI-SDR')

        plt.tight_layout(rect=(0, 0.03, 1, 0.95))
        plt.show()

    with open(results_dump_file, 'r') as f:
        results = json.load(f)

    plot_model_benefit_rate()
    plot_restoration_performance()


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description="Models benefit test")
    parser.add_argument("--option", type=int, default=0)
    args = parser.parse_args()

    match args.option:
        case 1:
            run_benefit_test(augmentation_config_path='E://music_restoration/dataset/configs/augmentation.yaml',
                             dataset_config_path='E://music_restoration/dataset/configs/dataset.yaml',
                             vocals_segan_checkpoint_path='checkpoints/vocals_generator_18.pkl',
                             bass_unet_checkpoint_path='checkpoints/bass_checkpoint_15.pth',
                             drums_unet_checkpoint_path='checkpoints/drums_checkpoint_23.pth',
                             other_unet_checkpoint_path='checkpoints/other_checkpoint_16.pth',
                             top_best_n=3)
        case 2:
            show_benefit_test_results(top_best_n=3)
        case _:
            print('No valid option supplied')
