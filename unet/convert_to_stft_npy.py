import os
import argparse
import soundfile as sf
import torch
import torchaudio
import numpy as np


def convert_wav_to_stft_npy(source_root: str,
                            target_root: str,
                            n_fft: int = 1024,
                            hop_length: int = 512):
    dataset_splits = ['train', 'val']
    pair_splits = ['clean', 'noisy']
    dataset_names = ['musdb', 'moisesdb', 'slakh2100']
    file_counters = {
        'train': {
            'musdb': (1, 105),
            'moisesdb': (1, 402),
            'slakh2100': (1, 189)
        },
        'val': {
            'musdb': (136, 150),
            'moisesdb': (517, 575),
            'slakh2100': (244, 270)
        }
    }

    if not os.path.exists(target_root):
        os.mkdir(target_root)
        print(f'Created directory {target_root}')

    sub_dirs = []
    for dataset_split in dataset_splits:
        ds_path = os.path.join(target_root, dataset_split)
        if not os.path.exists(ds_path):
            os.mkdir(ds_path)
            print(f'Created directory {ds_path}')

        for pair_split in pair_splits:
            ps_path = os.path.join(ds_path, pair_split)
            if not os.path.exists(ps_path):
                os.mkdir(ps_path)
                print(f'Created directory {ps_path}')

            sub_dirs.append((dataset_split, pair_split))

    stft = torchaudio.transforms.Spectrogram(n_fft=n_fft,
                                             hop_length=hop_length,
                                             power=None,
                                             center=True,
                                             pad_mode='reflect')

    for d_split, p_split in sub_dirs:
        sub_dir = os.path.join(d_split, p_split)
        source_sub_dir_full_path = os.path.join(source_root, sub_dir)
        for dataset_name in dataset_names:
            start_file_i, end_file_i = file_counters[d_split][dataset_name]
            for file_i in range(start_file_i, end_file_i + 1):
                audiofile_name = f'track_{dataset_name}_{file_i}'
                source_audiofile_full_path = os.path.join(source_sub_dir_full_path, audiofile_name + '.wav')

                if not os.path.exists(source_audiofile_full_path):
                    print(f'File {source_audiofile_full_path} was not found, skipping')
                    continue

                print(f'Found {source_audiofile_full_path}')
                target_file_path = os.path.join(target_root, sub_dir, audiofile_name + '.npy')

                audio, _ = sf.read(source_audiofile_full_path)
                if audio.ndim > 1:
                    audio = audio.mean(axis=1)
                audio_tensor = torch.tensor(audio, dtype=torch.float32)

                spec = stft(audio_tensor)
                stacked = torch.stack((spec.real, spec.imag), dim=0)
                stacked = stacked.permute(0, 2, 1)

                np.save(target_file_path, stacked.numpy())

            print(f'Saved {start_file_i}:{end_file_i} tracks for {sub_dir} subdirectory and {dataset_name} dataset')


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--src', type=str, required=True, help="Path to source wav dataset")
    parser.add_argument('--dst', type=str, required=True, help="Path to save npy dataset")
    args = parser.parse_args()

    convert_wav_to_stft_npy(args.src, args.dst)


if __name__ == '__main__':
    main()
