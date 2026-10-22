"""Run SINet-V2 on every generated image. Saves results/pred/<method>/<image_id>.png."""
from _common import parse_args


def main():
    args, cfg = parse_args(__doc__)
    # TODO: load the model once, predict each image, save the raw probability map.
    raise NotImplementedError


if __name__ == "__main__":
    main()
