import argparse
import os
import librosa
import torch
from scipy.io import wavfile

from model import Generator
from constants import Constants
from segan.inference import enhance


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Test Single Audio Enhancement')
    parser.add_argument('--file_name', type=str, required=True, help='audio file name')

    opt = parser.parse_args()
    FILE_NAME = opt.file_name

    generator = Generator()
    generator.load_state_dict(torch.load('saved_checkpoints/generator_0.pkl', map_location='cpu'))
    if torch.cuda.is_available():
        generator.cuda()

    noisy_mix, _ = librosa.load(FILE_NAME, sr=Constants.SAMPLE_RATE, mono=True)
    enhanced_speech = enhance(noisy_mix, generator)
    file_name = os.path.join(os.path.dirname(FILE_NAME),
                             'enhanced_{}.wav'.format(os.path.basename(FILE_NAME).split('.')[0]))
    wavfile.write(file_name, Constants.SAMPLE_RATE, enhanced_speech.T)
