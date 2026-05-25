import os
from .SCNet import SCNet
from scnet.tools.scnet_separator import SCNetSeparator
from ml_collections import ConfigDict
import argparse
import yaml


def parse_args():
    parser = argparse.ArgumentParser(description="Music Source Separation using SCNet")
    parser.add_argument('--input_dir', type=str, help='Input directory containing audio files')
    parser.add_argument('--output_dir', type=str, help='Output directory to save separated sources')
    parser.add_argument('--config_path', type=str, default='./conf/config.yaml', help='Path to configuration file')
    parser.add_argument('--checkpoint_path', type=str, default='./result/checkpoint.th', help='Path to model checkpoint file')
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    with open(args.config_path, 'r') as file:
          config = ConfigDict(yaml.load(file, Loader=yaml.FullLoader))

    if not os.path.exists(args.output_dir):
        os.mkdir(args.output_dir)

    model = SCNet(**config.model)
    model.eval()
    seperator = SCNetSeparator(model, args.checkpoint_path)
    seperator.process_directory(args.input_dir, args.output_dir)
