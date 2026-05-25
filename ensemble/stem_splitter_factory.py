import yaml
import torch
from ml_collections import ConfigDict

from ensemble.ensemble_config import EnsembleConfig

from scnet.SCNet import SCNet
from bs_roformer.models.bs_roformer import BSRoformer
from mel_band_roformer.models.mel_band_roformer_vocals import MelBandRoformerVocals
from demucs.pretrained import load_pretrained

from scnet.tools.scnet_separator import SCNetSeparator
from mel_band_roformer.tools.mel_band_roformer_vocals_separator import MelBandRoformerVocalsSeparator
from bs_roformer.tools.bs_roformer_separator import BSRoformerSeparator
from ht_demucs.tools.ht_demucs_separator import HTDemucsSeparator


class StemSplitterFactory:
    def __init__(self, config: EnsembleConfig):
        self.config = config

    def _get_device(self):
        device_str = 'cuda:0' if torch.cuda.is_available() else 'cpu'
        if torch.backends.mps.is_available():
            device_str = 'mps'

        return torch.device(device_str)

    def scnet(self):
        with open(self.config.scnet_config_path, 'r') as file:
            config = ConfigDict(yaml.load(file, Loader=yaml.FullLoader))

        model = SCNet(**config.model)
        model.eval()
        return SCNetSeparator(model, self.config.scnet_checkpoint_path)

    def scnet_large(self):
        with open(self.config.scnet_large_config_path, 'r') as file:
            config = ConfigDict(yaml.load(file, Loader=yaml.FullLoader))

        model = SCNet(**config.model)
        model.eval()
        return SCNetSeparator(model, self.config.scnet_large_checkpoint_path)

    def mel_band_roformer_vocals(self):
        with open(self.config.mel_band_roformer_vocals_config_path) as f:
            config = ConfigDict(yaml.load(f, Loader=yaml.FullLoader))

        model = MelBandRoformerVocals(**dict(config.model))
        device = self._get_device()

        model.load_state_dict(
            torch.load(self.config.mel_band_roformer_vocals_checkpoint_path, map_location=device)
        )
        model = model.to(device)
        return MelBandRoformerVocalsSeparator(config, model, device)

    def bs_roformer_vocals(self):
        return self._bs_roformer(self.config.bs_roformer_vocals_config_path, self.config.bs_roformer_vocals_checkpoint_path)

    def bs_roformer_bass(self):
        return self._bs_roformer(self.config.bs_roformer_bass_config_path, self.config.bs_roformer_bass_checkpoint_path)

    def bs_roformer_drums(self):
        return self._bs_roformer(self.config.bs_roformer_drums_config_path, self.config.bs_roformer_drums_checkpoint_path)

    def _bs_roformer(self, config_path, checkpoint_path):
        with open(config_path) as f:
            config = ConfigDict(yaml.load(f, Loader=yaml.FullLoader))

        model = BSRoformer(**dict(config.model))
        device = self._get_device()

        model.load_state_dict(
            torch.load(checkpoint_path, map_location=device, weights_only=True)
        )
        model = model.to(device)
        return BSRoformerSeparator(config, model, device)

    def ht_demucs(self):
        device = self._get_device()
        model = load_pretrained('demucs').to(device)
        return HTDemucsSeparator(model, device)
