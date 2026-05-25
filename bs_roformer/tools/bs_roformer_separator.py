import os
import time
import numpy as np
import soundfile as sf
import glob
import librosa
from tqdm.auto import tqdm
from vdb_roformer_utils import demix, prefer_target_instrument


class BSRoformerSeparator:
    def __init__(self, config, model, device):
        self.config = config
        self.model = model
        self.device = device

    def separate_music_file(self, mixed_sound_array):
        mix = np.stack([mixed_sound_array, mixed_sound_array], axis=0) if len(mixed_sound_array.shape) == 1 else mixed_sound_array.copy()

        return demix(self.config, self.model, mix.T, self.device, pbar=False)

    def run_folder(self, input_folder, output_folder, verbose=False):
        start_time = time.time()
        self.model.eval()
        all_mixtures_path = glob.glob(input_folder + '/*.*')
        all_mixtures_path.sort()
        sample_rate = 44100
        if 'sample_rate' in self.config.audio:
            sample_rate = self.config.audio['sample_rate']
        print('Total files found: {} Use sample rate: {}'.format(len(all_mixtures_path), sample_rate))

        instruments = prefer_target_instrument(self.config)

        os.makedirs(output_folder, exist_ok=True)

        if not verbose:
            all_mixtures_path = tqdm(all_mixtures_path, desc="Total progress")

        for path in all_mixtures_path:
            print("Starting processing track: ", path)
            if not verbose:
                all_mixtures_path.set_postfix({'track': os.path.basename(path)})
            try:
                mix, sr = librosa.load(path, sr=sample_rate, mono=False)
            except Exception as e:
                print('Cannot read track: {}'.format(path))
                print('Error message: {}'.format(str(e)))
                continue

            waveforms = self.separate_music_file(mix)

            for instr in instruments:
                file_name, _ = os.path.splitext(os.path.basename(path))
                output_file = os.path.join(output_folder, f"{file_name}_{instr}.wav")
                sf.write(output_file, waveforms[instr], sr, subtype='FLOAT')

        time.sleep(1)
        print("Elapsed time: {:.2f} sec".format(time.time() - start_time))
