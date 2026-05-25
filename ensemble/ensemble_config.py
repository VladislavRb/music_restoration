import os


class EnsembleConfig:
    def __init__(self, working_dir):
        self.working_dir = working_dir

    @property
    def all_results_json_path(self):
        return os.path.join(self.working_dir, 'ensemble', 'output', 'all_results.json')

    @property
    def best_results_json_path(self):
        return os.path.join(self.working_dir, 'ensemble', 'output', 'best_results.json')

    @property
    def scnet_config_path(self):
        return os.path.join(self.working_dir, 'scnet', 'config', 'config.yaml')

    @property
    def scnet_checkpoint_path(self):
        return os.path.join(self.working_dir, 'scnet', 'checkpoints', 'checkpoint.th')

    @property
    def scnet_large_config_path(self):
        return os.path.join(self.working_dir, 'scnet', 'config', 'config-large.yaml')

    @property
    def scnet_large_checkpoint_path(self):
        return os.path.join(self.working_dir, 'scnet', 'checkpoints', 'SCNet-large.th')

    @property
    def mel_band_roformer_vocals_config_path(self):
        return os.path.join(self.working_dir, 'mel_band_roformer', 'configs', 'config_vocals_mel_band_roformer.yaml')

    @property
    def mel_band_roformer_vocals_checkpoint_path(self):
        return os.path.join(self.working_dir, 'mel_band_roformer', 'checkpoints', 'MelBandRoformerVocals.ckpt')

    @property
    def bs_roformer_vocals_config_path(self):
        return os.path.join(self.working_dir, 'bs_roformer', 'configs', 'config_4_vocals_bs_roformer.yaml')

    @property
    def bs_roformer_vocals_checkpoint_path(self):
        return os.path.join(self.working_dir, 'bs_roformer', 'checkpoints', 'model_vocals_bs_roformer_ep_5_sdr_8.0972.ckpt')

    @property
    def bs_roformer_bass_config_path(self):
        return os.path.join(self.working_dir, 'bs_roformer', 'configs', 'config_4_bass_bs_roformer.yaml')

    @property
    def bs_roformer_bass_checkpoint_path(self):
        return os.path.join(self.working_dir, 'bs_roformer', 'checkpoints', 'model_bass_bs_roformer_ep_10_sdr_5.7862.ckpt')

    @property
    def bs_roformer_drums_config_path(self):
        return os.path.join(self.working_dir, 'bs_roformer', 'configs', 'config_4_drums_bs_roformer.yaml')

    @property
    def bs_roformer_drums_checkpoint_path(self):
        return os.path.join(self.working_dir, 'bs_roformer', 'checkpoints', 'model_drums_bs_roformer_ep_12_sdr_7.2279.ckpt')
