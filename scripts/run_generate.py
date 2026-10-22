"""data -> preprocess -> generate -> paint. Saves results/<method>/<image_id>.png."""
from _common import parse_args


def main():
    args, cfg = parse_args(__doc__)
    # TODO: for each image (seed = image_index), for each method:
    #   skip if the output already exists (survives Colab disconnects),
    #   otherwise generate, paint and save immediately.
    raise NotImplementedError


if __name__ == "__main__":
    main()
