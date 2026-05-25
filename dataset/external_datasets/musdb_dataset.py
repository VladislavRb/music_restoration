import musdb
from tqdm import tqdm

from ensemble.enums.stem import Stem
from dataset.enums.spoil_strategy import SpoilStrategy
from dataset.utils.dataset_creation_toolbox import DatasetCreationToolbox


class MusDBDataset:
    @staticmethod
    def migrate_data(dataset_path: str, toolbox: DatasetCreationToolbox):
        print('Processing MusDB')
        mus = musdb.DB(root=dataset_path, is_wav=True)
        for track in tqdm(mus):
            mix = track.audio
            sample_rate = track.rate

            original_stems = {
                Stem.Vocals: track.targets[Stem.Vocals.value].audio,
                Stem.Bass: track.targets[Stem.Bass.value].audio,
                Stem.Drums: track.targets[Stem.Drums.value].audio,
                Stem.Other: track.targets[Stem.Other.value].audio
            }

            spoil_strategy = toolbox.get_spoil_strategy()
            match spoil_strategy:
                case SpoilStrategy.SpoilTrackThenSplit:
                    toolbox.spoil_track_then_split(mix=mix,
                                                   sr=sample_rate,
                                                   original_stems=original_stems)
                case SpoilStrategy.SpoilStems:
                    toolbox.spoil_stems(sr=sample_rate,
                                        original_stems=original_stems)
                case SpoilStrategy.ClrSpoilTrackThenSplit:
                    toolbox.clr_spoil_track_then_split(mix=mix,
                                                       sr=sample_rate,
                                                       original_stems=original_stems)
                case SpoilStrategy.ClrSpoilStems:
                    toolbox.clr_spoil_stems(sr=sample_rate,
                                            original_stems=original_stems)
                case SpoilStrategy.ClrShuffleChunks:
                    toolbox.clr_shuffle_chunks(sr=sample_rate,
                                               original_stems=original_stems)
