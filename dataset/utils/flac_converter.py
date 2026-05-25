import os
import ffmpeg
import argparse
import shutil
from multiprocessing.dummy import Pool as ThreadPool
from distutils.util import strtobool


def _flac_to_wav(input_path, output_dir, verbose=False):
    basename = os.path.splitext(os.path.basename(input_path))[0]
    output_path = os.path.join(output_dir, basename + '.wav')
    ffmpeg.input(input_path).output(output_path).run(overwrite_output=not verbose)


def _make_track_subset(input_dir, start=None, end=None):
    track_directories = sorted([os.path.join(input_dir, d)
                                for d in os.listdir(input_dir)
                                if os.path.isdir(os.path.join(input_dir, d))])

    if start is not None and end is not None:
        track_directories = track_directories[start-1:end-1]
    elif start is not None:
        track_directories = track_directories[start-1:]
    elif end is not None:
        track_directories = track_directories[:end-1]

    return track_directories


def _convert_folder(in_track_dir, mix_name, output_base_dir, ffmpeg_func, verbose=False):
    track_dir_basename = os.path.basename(in_track_dir)
    in_mix_path = os.path.join(in_track_dir, mix_name)
    out_track_dir = os.path.join(output_base_dir, track_dir_basename)
    out_stems_dir = os.path.join(out_track_dir, 'stems')
    os.makedirs(out_stems_dir, exist_ok=True)

    shutil.copy(os.path.join(in_track_dir, 'metadata.yaml'),
                os.path.join(out_track_dir, 'metadata.yaml'))
    shutil.copy(os.path.join(in_track_dir, 'all_src.mid'),
                os.path.join(out_track_dir, 'all_src.mid'))
    shutil.copytree(os.path.join(in_track_dir, 'MIDI'),
                    os.path.join(out_track_dir, 'MIDI'))

    ffmpeg_func(in_mix_path, out_track_dir)

    in_stems_dir = os.path.join(in_track_dir, 'stems')
    for src in os.listdir(in_stems_dir):
        src_path = os.path.join(in_stems_dir, src)
        ffmpeg_func(src_path, out_stems_dir, verbose=verbose)


def _apply_ffmpeg(base_dir, output_dir, start=None, end=None, n_threads=1, verbose=False):
    ffmpeg_func = _flac_to_wav
    mix_name = 'mix.flac'

    track_directories = _make_track_subset(base_dir, start, end)

    def _apply_convert_dir(in_track_dir):
        _convert_folder(in_track_dir, mix_name, output_dir,
                        ffmpeg_func, verbose=verbose)

    if n_threads > 1:
        pool = ThreadPool(n_threads)
        pool.map(_apply_convert_dir, track_directories)
    else:
        for track_directory in track_directories:
            _apply_convert_dir(track_directory)
        print('Finished')


if __name__ == '__main__':

    parser = argparse.ArgumentParser()
    parser.add_argument('--input-dir', '-i', type=str, required=True,
                        help='Base path to input directory. (Required)')
    parser.add_argument('--output-dir', '-o', type=str, required=True,
                        help='Base path to output directory. (Required)')
    parser.add_argument('--start', '-s', type=int, default=None, required=False,
                        help='If converting a subset, the lowest Track ID. (Optional)')
    parser.add_argument('--end', '-e', type=int, default=None, required=False,
                        help='If converting a subset, the highest Track ID. (Optional)')
    parser.add_argument('--num-threads', '-t', type=int, default=1, required=False,
                        help='Number of threads to spawn to convert. (Optional)')
    parser.add_argument('--verbose', '-v', type=lambda x:bool(strtobool(x)), default=False,
                        required=False,
                        help='Whether to print messages while processing. (Optional)')

    args = parser.parse_args()
    _apply_ffmpeg(args.input_dir, args.output_dir, args.start, args.end, args.num_threads, args.verbose)
