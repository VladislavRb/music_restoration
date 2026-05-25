import soundfile as sf


class WavUtils:
    @staticmethod
    def check_format(input_audiofile_path, output_audiofile_path):
        if not input_audiofile_path[-3:] == 'wav':
            raise Exception('input file should have wav format')
        if not output_audiofile_path[-3:] == 'wav':
            raise Exception('output file should have wav format')

    @staticmethod
    def duration_in_seconds(input_audiofile_path):
        with sf.SoundFile(input_audiofile_path) as audio:
            return len(audio) / audio.samplerate
