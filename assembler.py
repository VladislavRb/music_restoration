import numpy as np
import librosa

from utils import to_channels_length_shape, to_length_channels_shape


class Assembler:
    @staticmethod
    def assemble(stems: list[np.ndarray], algorithm='sum_wave'):
        """
        :param stems: Stems to assemble
        :param algorithm: One of sum_wave, avg_wave, median_wave, min_wave, max_wave,
        sum_fft, avg_fft, median_fft, min_fft, max_fft
        :return: averaged waveform in shape (channels, length)
        """

        if len(stems) == 0:
            raise Exception('Stem list to assemble is empty')

        if len(stems) == 1:
            return stems[0]

        reshaped_stems = [to_channels_length_shape(stem) for stem in stems]
        min_len = min(stem.shape[1] for stem in reshaped_stems)
        clipped_stems = [stem[:, :min_len] for stem in reshaped_stems]

        assembled = Assembler._average_waveforms(clipped_stems, algorithm)

        max_amp = np.max(np.abs(assembled))
        if max_amp > 1.0:
            assembled = assembled / max_amp

        return to_length_channels_shape(assembled)

    @staticmethod
    def _average_waveforms(pred_track, algorithm):
        pred_track = np.array(pred_track)
        final_length = pred_track.shape[-1]

        mod_track = []
        for i in range(pred_track.shape[0]):
            if algorithm in ['sum_wave', 'avg_wave', 'median_wave', 'min_wave', 'max_wave']:
                mod_track.append(pred_track[i])
            elif algorithm in ['sum_fft', 'avg_fft', 'min_fft', 'max_fft', 'median_fft']:
                spec = Assembler._stft(pred_track[i], nfft=2048, hl=1024)
                mod_track.append(spec)
        pred_track = np.array(mod_track)

        if algorithm in ['sum_wave']:
            pred_track = pred_track.sum(axis=0)
        elif algorithm in ['avg_wave']:
            pred_track = pred_track.mean(axis=0)
        elif algorithm in ['median_wave']:
            pred_track = np.median(pred_track, axis=0)
        elif algorithm in ['min_wave']:
            pred_track = np.array(pred_track)
            pred_track = Assembler._lambda_min(pred_track, axis=0, key=np.abs)
        elif algorithm in ['max_wave']:
            pred_track = np.array(pred_track)
            pred_track = Assembler._lambda_max(pred_track, axis=0, key=np.abs)
        elif algorithm in ['sum_fft']:
            pred_track = pred_track.sum(axis=0)
            pred_track = Assembler._istft(pred_track, 1024, final_length)
        elif algorithm in ['avg_fft']:
            pred_track = pred_track.mean(axis=0)
            pred_track = Assembler._istft(pred_track, 1024, final_length)
        elif algorithm in ['min_fft']:
            pred_track = np.array(pred_track)
            pred_track = Assembler._lambda_min(pred_track, axis=0, key=np.abs)
            pred_track = Assembler._istft(pred_track, 1024, final_length)
        elif algorithm in ['max_fft']:
            pred_track = np.array(pred_track)
            pred_track = Assembler._absmax(pred_track, axis=0)
            pred_track = Assembler._istft(pred_track, 1024, final_length)
        elif algorithm in ['median_fft']:
            pred_track = np.array(pred_track)
            pred_track = np.median(pred_track, axis=0)
            pred_track = Assembler._istft(pred_track, 1024, final_length)
        return pred_track

    @staticmethod
    def _stft(wave, nfft, hl):
        wave_left = np.asfortranarray(wave[0])
        wave_right = np.asfortranarray(wave[1])
        spec_left = librosa.stft(wave_left, n_fft=nfft, hop_length=hl)
        spec_right = librosa.stft(wave_right, n_fft=nfft, hop_length=hl)
        spec = np.asfortranarray([spec_left, spec_right])
        return spec

    @staticmethod
    def _istft(spec, hl, length):
        spec_left = np.asfortranarray(spec[0])
        spec_right = np.asfortranarray(spec[1])
        wave_left = librosa.istft(spec_left, hop_length=hl, length=length)
        wave_right = librosa.istft(spec_right, hop_length=hl, length=length)
        wave = np.asfortranarray([wave_left, wave_right])
        return wave

    @staticmethod
    def _absmax(a, *, axis):
        dims = list(a.shape)
        dims.pop(axis)
        indices = np.ogrid[tuple(slice(0, d) for d in dims)]
        argmax = np.abs(a).argmax(axis=axis)
        indices.insert((len(a.shape) + axis) % len(a.shape), argmax)
        return a[tuple(indices)]

    @staticmethod
    def _absmin(a, *, axis):
        dims = list(a.shape)
        dims.pop(axis)
        indices = np.ogrid[tuple(slice(0, d) for d in dims)]
        argmax = np.abs(a).argmin(axis=axis)
        indices.insert((len(a.shape) + axis) % len(a.shape), argmax)
        return a[tuple(indices)]

    @staticmethod
    def _lambda_max(arr, axis=None, key=None, keepdims=False):
        idxs = np.argmax(key(arr), axis)
        if axis is not None:
            idxs = np.expand_dims(idxs, axis)
            result = np.take_along_axis(arr, idxs, axis)
            if not keepdims:
                result = np.squeeze(result, axis=axis)
            return result
        else:
            return arr.flatten()[idxs]

    @staticmethod
    def _lambda_min(arr, axis=None, key=None, keepdims=False):
        idxs = np.argmin(key(arr), axis)
        if axis is not None:
            idxs = np.expand_dims(idxs, axis)
            result = np.take_along_axis(arr, idxs, axis)
            if not keepdims:
                result = np.squeeze(result, axis=axis)
            return result
        else:
            return arr.flatten()[idxs]
