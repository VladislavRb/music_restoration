import os
import argparse
import numpy as np


def check_stft_sizes(source_root: str):
    dataset_splits = ['train', 'val']
    pair_splits = ['clean', 'noisy']
    min_frames, max_frames = np.inf, 0
    min_file, max_file = '', ''

    for d_split in dataset_splits:
        for p_split in pair_splits:
            sub_dir = os.path.join(source_root, d_split, p_split)
            for npy_filename in os.listdir(sub_dir):
                npy_full_path = os.path.join(sub_dir, npy_filename)
                spec = np.load(npy_full_path)

                if spec.shape[-1] < min_frames:
                    min_frames = spec.shape[-1]
                    min_file = npy_full_path
                if spec.shape[-1] > max_frames:
                    max_frames = spec.shape[-1]
                    max_file = npy_full_path

    print(f'min file: {min_file}, {min_frames} frames; max file: {max_file}, {max_frames} frames')


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--src', type=str, required=True, help="Path to source wav dataset")
    args = parser.parse_args()

    check_stft_sizes(args.src)

if __name__ == '__main__':
    main()
