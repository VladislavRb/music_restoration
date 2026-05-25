import random
import subprocess

from dataset.utils.wav_utils import WavUtils


class DynamicAudioSpoiler:
    @staticmethod
    def random_volume_fluctuations(input_audiofile_path, output_audiofile_path, min_gain=-10, max_gain=10):
        WavUtils.check_format(input_audiofile_path, output_audiofile_path)

        filter_chain = []
        input_audiofile_duration = int(WavUtils.duration_in_seconds(input_audiofile_path))

        for current_second in range(input_audiofile_duration):
            gain = round(random.uniform(min_gain, max_gain), 1)
            gain = 10 ** (gain / 20)
            gain_duration = random.uniform(0.3, 0.7)

            filter_chain.append(f'volume={gain}:enable="between(t\,{current_second}\,{current_second + gain_duration})"')

        filters = ', '.join(filter_chain)
        subprocess.call(f'ffmpeg -y -i {input_audiofile_path} -af "{filters}" {output_audiofile_path} -loglevel quiet')

    @staticmethod
    def clipping(input_audiofile_path, output_audiofile_path):
        WavUtils.check_format(input_audiofile_path, output_audiofile_path)

        # volume_filter = f'aresample=async=1, dynaudnorm=f=100, acrusher=level_in=1:level_out=1:bits=4:mode=log'
        volume_filter = 'acrusher=level_in=1:level_out=1:bits=4:mode=log, compand=attacks=0:points=-90/-90|-3/-3|0/-3'
        subprocess.call(f'ffmpeg -y -i {input_audiofile_path} -af "{volume_filter}" {output_audiofile_path} -loglevel quiet')
