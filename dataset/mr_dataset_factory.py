import yaml
from ml_collections import ConfigDict

from ensemble.ensemble_dream_team import EnsembleDreamTeam
from dataset.utils.dataset_creation_toolbox import DatasetCreationToolbox
from dataset.wrappers.audio_spoiler_wrapper import AudioSpoilerWrapper
from dataset.wrappers.soft_spoiler_wrapper import SoftSpoilerWrapper

from dataset.external_datasets.musdb_dataset import MusDBDataset
from dataset.external_datasets.moisesdb_dataset import MoisesDBDataset
from dataset.external_datasets.slakh2100_dataset import Slakh2100Dataset


class MRDatasetFactory:
    def __init__(self,
                 augmentation_config_path: str,
                 dataset_config_path: str,
                 ensemble_dream_team: EnsembleDreamTeam,
                 selector):
        with open(dataset_config_path) as f:
            self.dataset_config = ConfigDict(yaml.load(f, Loader=yaml.FullLoader))

        with open(augmentation_config_path) as f:
            self.augmentation_config = ConfigDict(yaml.load(f, Loader=yaml.FullLoader))
            self.audio_spoiler_wrapper = AudioSpoilerWrapper(self.augmentation_config, selector)
            self.soft_spoiler_wrapper = SoftSpoilerWrapper(self.augmentation_config, selector)

        self.ensemble_dream_team = ensemble_dream_team

    def create(self, dataset_folder_path: str, base_dataset_name: str | None = None):
        toolbox = self.create_toolbox(dataset_folder_path, base_dataset_name)

        if base_dataset_name == 'musdb':
            MusDBDataset.migrate_data(self.dataset_config.musdb, toolbox)
        elif base_dataset_name == 'moisesdb':
            MoisesDBDataset.migrate_data(self.dataset_config.moisesdb, toolbox)
        elif base_dataset_name == 'slakh2100':
            Slakh2100Dataset.migrate_data(self.dataset_config.slakh2100, toolbox)
        elif base_dataset_name is None:
            MusDBDataset.migrate_data(self.dataset_config.musdb, toolbox)
            MoisesDBDataset.migrate_data(self.dataset_config.moisesdb, toolbox)
            Slakh2100Dataset.migrate_data(self.dataset_config.slakh2100, toolbox)
        else:
            raise Exception(f'Unrecognized base dataset {base_dataset_name}')

    def create_toolbox(self, dataset_folder_path, base_dataset_name):
        return DatasetCreationToolbox(augmentation_config=self.augmentation_config,
                                      audio_spoiler_wrapper=self.audio_spoiler_wrapper,
                                      soft_spoiler_wrapper=self.soft_spoiler_wrapper,
                                      ensemble_dream_team=self.ensemble_dream_team,
                                      dataset_folder_path=dataset_folder_path,
                                      base_dataset_name=base_dataset_name)
