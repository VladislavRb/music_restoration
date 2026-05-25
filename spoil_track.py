import os
import shutil
import argparse
import soundfile as sf

from dataset.mr_dataset_factory import MRDatasetFactory
from dataset.range_value_selectors import random_selector
from ensemble.ensemble_config import EnsembleConfig
from ensemble.ensemble_dream_team import EnsembleDreamTeam
from ensemble.stem_splitter_factory import StemSplitterFactory


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description="Inference")
    parser.add_argument("--input_file", type=str, required=True)
    args = parser.parse_args()

    ensemble_dream_team = EnsembleDreamTeam(StemSplitterFactory(EnsembleConfig(os.getcwd())))
    mr_dataset_factory = MRDatasetFactory(
        augmentation_config_path='E://music_restoration/dataset/configs/augmentation.yaml',
        dataset_config_path='E://music_restoration/dataset/configs/dataset.yaml',
        ensemble_dream_team=ensemble_dream_team,
        selector=random_selector)

    toolbox = mr_dataset_factory.create_toolbox('temp', '')
    shutil.rmtree('temp')

    mix, sr = sf.read(args.input_file)
    spoiled_mix = toolbox.get_stts_spoiled_mix(mix, sr, False)
    sf.write('spoiled.wav', spoiled_mix, samplerate=sr, subtype='FLOAT')
