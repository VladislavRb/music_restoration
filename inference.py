import os
import argparse
import soundfile as sf

from assembler import Assembler
from unet.train import get_device
from unet.inference import unet_process_stem
from segan.inference import segan_process_stem
from ensemble.enums.stem import Stem
from ensemble.ensemble_config import EnsembleConfig
from ensemble.ensemble_dream_team import EnsembleDreamTeam
from ensemble.stem_splitter_factory import StemSplitterFactory
from utils import get_unet_model, get_segan_model


def process_audiofile(input_filepath,
                      output_filepath,
                      vocals_segan_checkpoint_path,
                      bass_unet_checkpoint_path,
                      drums_unet_checkpoint_path,
                      other_unet_checkpoint_path):
    ensemble_dream_team = EnsembleDreamTeam(StemSplitterFactory(EnsembleConfig(os.getcwd())))
    device = get_device()

    vocals_segan = get_segan_model(vocals_segan_checkpoint_path, device)
    bass_unet = get_unet_model(bass_unet_checkpoint_path, device)
    drums_unet = get_unet_model(drums_unet_checkpoint_path, device)
    other_unet = get_unet_model(other_unet_checkpoint_path, device)

    mix, sr = sf.read(input_filepath, dtype='float32')
    stems = ensemble_dream_team.separate(mix, sr)

    denoised_vocals = segan_process_stem(stems[Stem.Vocals], sr, vocals_segan)
    denoised_bass = unet_process_stem(stems[Stem.Bass], bass_unet, device)
    denoised_drums = unet_process_stem(stems[Stem.Drums], drums_unet, device)
    denoised_other = unet_process_stem(stems[Stem.Other], other_unet, device)

    denoised_mix = Assembler.assemble([denoised_vocals, denoised_bass, denoised_drums, denoised_other])
    sf.write(output_filepath, denoised_mix, sr, subtype='FLOAT')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description="Inference")
    parser.add_argument("--input_file", type=str, required=True)
    args = parser.parse_args()

    process_audiofile(input_filepath=args.input_file,
                      output_filepath='denoised.wav',
                      vocals_segan_checkpoint_path='checkpoints/vocals_generator_18.pkl',
                      bass_unet_checkpoint_path='checkpoints/bass_checkpoint_15.pth',
                      drums_unet_checkpoint_path='checkpoints/drums_checkpoint_23.pth',
                      other_unet_checkpoint_path='checkpoints/other_checkpoint_16.pth')
