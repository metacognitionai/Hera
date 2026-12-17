"""Find ffmpeg for the video tools, including imageio-ffmpeg's bundled binary."""
from hera_eval.paths import ffmpeg_binary


def ffmpeg_executable() -> str:
    """The ffmpeg to encode with: HERA_FFMPEG, one on PATH, the shared copy, or imageio-ffmpeg's."""
    binary = ffmpeg_binary()
    if binary:
        return binary

    import imageio_ffmpeg
    return imageio_ffmpeg.get_ffmpeg_exe()
