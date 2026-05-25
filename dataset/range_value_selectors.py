import random


def random_selector(range_config):
    if 'min' not in range_config or 'max' not in range_config:
        raise Exception('Range configuration must contain min and max values')

    return random.uniform(range_config.min, range_config.max)


def max_selector(range_config):
    if 'max' not in range_config:
        raise Exception('Range configuration must contain max value')

    return range_config.max


def min_selector(range_config):
    if 'min' not in range_config:
        raise Exception('Range configuration must contain min value')

    return range_config.min
