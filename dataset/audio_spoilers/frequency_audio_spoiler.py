import subprocess

from dataset.utils.wav_utils import WavUtils


class FrequencyAudioSpoiler:
    @staticmethod
    def remove_frequencies(input_audiofile_path, output_audiofile_path, removed_frequencies):
        filter_frequency_data = [{'frequency': rf, 'width': 400, 'gain': -30} for rf in removed_frequencies]
        FrequencyAudioSpoiler.filter(input_audiofile_path, output_audiofile_path, filter_frequency_data)

    @staticmethod
    def resonance_peaks(input_audiofile_path, output_audiofile_path, frequency_peaks):
        filter_frequency_data = [{'frequency': fp, 'width': 50, 'gain': 15} for fp in frequency_peaks]
        FrequencyAudioSpoiler.filter(input_audiofile_path, output_audiofile_path, filter_frequency_data)

    @staticmethod
    def filter(input_audiofile_path, output_audiofile_path, filter_frequency_data):
        WavUtils.check_format(input_audiofile_path, output_audiofile_path)

        equalizer_arg_list = ', '.join(
            [f'equalizer=f={item["frequency"]}:width_type=h:width={item["width"]}:g={item["gain"]}' for item in filter_frequency_data])
        subprocess.call(
            f'ffmpeg -y -i {input_audiofile_path} -af "{equalizer_arg_list}" {output_audiofile_path} -loglevel quiet')
