from unet.train import get_unet_args
from unet.model import MultiStage_denoise


if __name__ == "__main__":
    MultiStage_denoise(get_unet_args())
