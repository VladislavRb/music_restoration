import numpy as np
from tqdm import tqdm
import os
import glob
import time
import soundfile as sf

from vdb_roformer_utils import demix


class MelBandRoformerVocalsSeparator:
    def __init__(self, config, model, device):
        self.config = config
        self.model = model
        self.device = device

    def separate_music_file(self, mixed_sound_array):
        is_original_mono = len(mixed_sound_array.shape) == 1
        mix = np.stack([mixed_sound_array, mixed_sound_array], axis=-1) if is_original_mono else mixed_sound_array

        res = demix(self.config, self.model, mix.T, self.device)

        vocals_output = res['vocals']
        if is_original_mono:
            vocals_output = vocals_output[:, 0]

        return {'vocals': vocals_output}

    def run_folder(self, input_folder, output_folder, verbose=False):
        start_time = time.time()
        self.model.eval()
        all_mixtures_path = glob.glob(input_folder + '/*.wav')
        total_tracks = len(all_mixtures_path)
        print('Total tracks found: {}'.format(total_tracks))

        if not os.path.isdir(output_folder):
            os.mkdir(output_folder)

        if not verbose:
            all_mixtures_path = tqdm(all_mixtures_path)

        for track_number, path in enumerate(all_mixtures_path, 1):
            print(f"\nProcessing track {track_number}/{total_tracks}: {os.path.basename(path)}")

            mix, sr = sf.read(path)
            vocals_output = self.separate_music_file(mix)

            vocals_path = "{}/{}_vocals.wav".format(output_folder, os.path.basename(path)[:-4])
            sf.write(vocals_path, vocals_output, sr, subtype='FLOAT')

            original_mix, _ = sf.read(path)
            instrumental = original_mix - vocals_output

            instrumental_path = "{}/{}_instrumental.wav".format(output_folder, os.path.basename(path)[:-4])
            sf.write(instrumental_path, instrumental, sr, subtype='FLOAT')

        time.sleep(1)
        print("Elapsed time: {:.2f} sec".format(time.time() - start_time))
