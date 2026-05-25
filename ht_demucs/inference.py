import os
import torch
import torchaudio
import soundfile as sf
from ht_demucs.tools.ht_demucs_separator import HTDemucsSeparator
from demucs.pretrained import load_pretrained


if __name__ == "__main__":
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    model = load_pretrained('demucs').to(device)

    separator = HTDemucsSeparator(model, device)
    waveform, sample_rate = torchaudio.load('../scnet/test/JID.wav')
    estimates = separator.separate_music_file(waveform)

    for instr, stem in estimates.items():
        output_file_name = os.path.join('output', f'{instr}.wav')
        sf.write(output_file_name, stem.cpu().T.numpy(), sample_rate, subtype='FLOAT')
