import os
import subprocess

from dataset.utils.wav_utils import WavUtils


class CompressionAudioSpoiler:
    @staticmethod
    def mp3_quality_compression(input_audiofile_path, output_audiofile_path):
        WavUtils.check_format(input_audiofile_path, output_audiofile_path)

        temp_mp3 = 'temp.mp3'
        subprocess.call(f'ffmpeg -y -i {input_audiofile_path} -b:a 32k {temp_mp3} -loglevel quiet')
        subprocess.call(f'ffmpeg -y -i {temp_mp3} {output_audiofile_path} -loglevel quiet')
        os.remove(temp_mp3)

    @staticmethod
    def phone_quality_compression(input_audiofile_path, output_audiofile_path):
        WavUtils.check_format(input_audiofile_path, output_audiofile_path)

        subprocess.call(f'ffmpeg -y -i {input_audiofile_path} -ar 8000 -ac 1 -af "highpass=f=300, lowpass=f=3400" {output_audiofile_path} -loglevel quiet')
