from enum import Enum


class Separator(Enum):
    SCNet = 'SCNet'
    SCNetLarge = 'SCNet Large'
    MelBandRoformerVocals = 'MelBandRoformer Vocals'
    BSRoformerVocals = 'BSRoformer Vocals'
    BSRoformerBass = 'BSRoformer Bass'
    BSRoformerDrums = 'BSRoformer Drums'
    HTDemucs = 'HTDemucs'
