import random
import subprocess

from dataset.utils.wav_utils import WavUtils


class GlitchesAudioSpoiler:
    @staticmethod
    def interruptions(input_audiofile_path, output_audiofile_path, drop_chance=0.5):
        WavUtils.check_format(input_audiofile_path, output_audiofile_path)

        filter_chain = []
        input_audiofile_duration = int(WavUtils.duration_in_seconds(input_audiofile_path))

        for current_second in range(input_audiofile_duration):
            if random.random() < drop_chance:
                drop_length = random.uniform(0.1, 0.5)

                end_time = min(current_second + drop_length, input_audiofile_duration)
                filter_chain.append(f'volume=0:enable="between(t\,{current_second}\,{end_time})"')

        if len(filter_chain) == 0:
            filter_chain.append('volume=0:enable="between(t\,0\,0.1)"')

        filters = ', '.join(filter_chain)
        subprocess.call(f'ffmpeg -y -i {input_audiofile_path} -af "{filters}" {output_audiofile_path} -loglevel quiet')

    @staticmethod
    def reverb_and_phase(input_audiofile_path, output_audiofile_path, reverb_gain=0.5, delay=100, decay=0.6, speed=0.5, depth=0.8):
        WavUtils.check_format(input_audiofile_path, output_audiofile_path)

        reverb_and_phase_filter = f'aecho=0.8:{decay}:{delay}:{reverb_gain}, aphaser={speed}:{depth}:0.5:0.5'
        subprocess.call(f'ffmpeg -y -i {input_audiofile_path} -af "{reverb_and_phase_filter}" {output_audiofile_path} -loglevel quiet')
