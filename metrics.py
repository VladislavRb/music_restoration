import numpy as np


# (ch, length)
def get_metrics(metrics, reference, estimate):
    result = dict()
    if 'sdr' in metrics:
        references = np.expand_dims(reference, axis=0)
        estimates = np.expand_dims(estimate, axis=0)
        result['sdr'] = sdr(references, estimates)[0]
    if 'si_sdr' in metrics:
        result['si_sdr'] = si_sdr(reference, estimate)

    return result


def sdr(references, estimates):
    # compute SDR for one song
    delta = 1e-7  # avoid numerical errors
    num = np.sum(np.square(references), axis=(1, 2))
    den = np.sum(np.square(references - estimates), axis=(1, 2))
    num += delta
    den += delta
    return 10 * np.log10(num / den)


def si_sdr(reference, estimate):
    eps = 1e-07
    scale = np.sum(estimate * reference + eps, axis=(0, 1)) / np.sum(reference**2 + eps, axis=(0, 1))
    scale = np.expand_dims(scale, axis=(0, 1))  # shape - [50, 1]
    reference = reference * scale

    noise = reference - estimate
    si_sdr_value = 10 * np.log10(np.sum(reference**2, axis=(0, 1)) / (np.sum(noise**2, axis=(0, 1)) + eps) + eps)
    return np.mean(si_sdr_value)
