import json
import yaml
import musdb
import argparse
import matplotlib.pyplot as plt
from tqdm import tqdm
from ml_collections import ConfigDict

from metrics import si_sdr
from assembler import Assembler
from ensemble.enums.stem import Stem


results_dump_file = 'saved_results/assembler_test_results.json'


def run_assembler_test(dataset_config_path):
    with open(dataset_config_path) as f:
        dataset_config = ConfigDict(yaml.load(f, Loader=yaml.FullLoader))

    assembler_methods = ['sum_wave',
                         'avg_wave',
                         'median_wave',
                         'min_wave',
                         'max_wave',
                         'sum_fft',
                         'avg_fft',
                         'median_fft',
                         'min_fft',
                         'max_fft']

    mus = musdb.DB(root=dataset_config.musdb, is_wav=True)
    results = {am: [] for am in assembler_methods}

    for i, track in tqdm(enumerate(mus)):
        try:
            mix = track.audio

            original_stems = [
                track.targets[Stem.Vocals.value].audio,
                track.targets[Stem.Bass.value].audio,
                track.targets[Stem.Drums.value].audio,
                track.targets[Stem.Other.value].audio
            ]

            for assembler_method in assembler_methods:
                assembled_track = Assembler.assemble(original_stems, assembler_method)
                results[assembler_method].append(si_sdr(mix, assembled_track))

            with open(results_dump_file, 'w') as f:
                json.dump(results, f, indent=2)
        except:
            print(f'Skipped track {i}')
            continue


def show_assembler_test_results():
    with open(results_dump_file, 'r') as f:
        results = json.load(f)

    assembler_methods = ['sum_wave',
                         'avg_wave',
                         'median_wave',
                         'min_wave',
                         'max_wave',
                         'sum_fft',
                         'avg_fft',
                         'median_fft',
                         'min_fft',
                         'max_fft']
    scores = [results[method] for method in assembler_methods]

    plt.figure(figsize=(10, 6))
    plt.boxplot(scores, tick_labels=assembler_methods, showmeans=True)
    plt.title("SI-SDR Distribution per assembler method")
    plt.xlabel("Assembler method")
    plt.ylabel("SI-SDR")
    plt.grid(True, linestyle='--', alpha=0.5)
    plt.xticks(rotation=45)
    plt.tight_layout()
    plt.show()


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description="Assembler test")
    parser.add_argument("--option", type=int, default=0)
    args = parser.parse_args()

    match args.option:
        case 1:
            run_assembler_test(dataset_config_path='E://music_restoration/dataset/configs/dataset.yaml')
        case 2:
            show_assembler_test_results()
        case _:
            print('No valid option supplied')
