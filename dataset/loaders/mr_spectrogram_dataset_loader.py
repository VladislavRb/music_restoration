import os
import torch
import soundfile as sf
import torchaudio
import numpy as np
from torch.utils.data import Dataset


class MRSpectrogramDatasetLoader(Dataset):
    SAMPLE_RATE = 44100

    def __init__(self,
                 noisy_dir: str,
                 clean_dir: str,
                 segment_length: int,
                 hop_size: int = None,
                 n_fft: int = 2048,
                 hop_length: int = 512,
                 pad_to_full_chunk: bool = False):
        self.noisy_dir = noisy_dir
        self.clean_dir = clean_dir
        self.segment_length = segment_length
        self.hop_size = hop_size if hop_size is not None else segment_length
        assert self.hop_size <= self.segment_length

        self.n_fft = n_fft
        self.hop_length = hop_length
        self.pad_to_full_chunk = pad_to_full_chunk

        self.file_list = sorted(os.listdir(clean_dir))
        self.index_map = []

        self._fill_index_map()

        self.stft = torchaudio.transforms.Spectrogram(n_fft=self.n_fft, hop_length=self.hop_length, power=None)

    def __len__(self):
        return len(self.index_map)

    def __getitem__(self, idx):
        audio_filename, offset = self.index_map[idx]
        clean_path = os.path.join(self.clean_dir, audio_filename)
        noisy_path = os.path.join(self.noisy_dir, audio_filename)

        clean_audio_chunk, sr1 = sf.read(clean_path, start=offset, stop=offset + self.segment_length)
        noisy_audio_chunk, sr2 = sf.read(noisy_path, start=offset, stop=offset + self.segment_length)

        assert sr1 == sr2 == MRSpectrogramDatasetLoader.SAMPLE_RATE

        if clean_audio_chunk.ndim > 1:
            clean_audio_chunk = clean_audio_chunk.mean(axis=1)
        if noisy_audio_chunk.ndim > 1:
            noisy_audio_chunk = noisy_audio_chunk.mean(axis=1)

        if len(clean_audio_chunk) < self.segment_length:
            pad_len = self.segment_length - len(clean_audio_chunk)
            clean_audio_chunk = np.pad(clean_audio_chunk, (0, pad_len), mode='constant')
            noisy_audio_chunk = np.pad(noisy_audio_chunk, (0, pad_len), mode='constant')

        clean_tensor = torch.tensor(clean_audio_chunk, dtype=torch.float32)
        noisy_tensor = torch.tensor(noisy_audio_chunk, dtype=torch.float32)

        clean_spec = self.stft(clean_tensor)
        noisy_spec = self.stft(noisy_tensor)

        clean_out = torch.stack((clean_spec.real, clean_spec.imag), dim=0)
        noisy_out = torch.stack((noisy_spec.real, noisy_spec.imag), dim=0)

        return noisy_out, clean_out

    def _fill_index_map(self):
        for audio_filename in self.file_list:
            clean_path = os.path.join(self.clean_dir, audio_filename)
            audio, sr = sf.read(clean_path)
            assert sr == MRSpectrogramDatasetLoader.SAMPLE_RATE, f"Sample rate mismatch in {audio_filename}"

            total_length = audio.shape[0]
            num_chunks = max(1, (total_length - self.segment_length) // self.hop_size + 1)

            for i in range(num_chunks):
                offset = i * self.hop_size
                self.index_map.append((audio_filename, offset))

            if self.pad_to_full_chunk and (total_length - num_chunks * self.hop_size) < self.segment_length:
                final_offset = total_length - self.segment_length
                if final_offset > 0:
                    self.index_map.append((audio_filename, final_offset))
