from enum import Enum


class SpoilStrategy(Enum):
    SpoilTrackThenSplit = 0
    SpoilStems = 1
    ClrSpoilTrackThenSplit = 2
    ClrSpoilStems = 3
    ClrShuffleChunks = 4
