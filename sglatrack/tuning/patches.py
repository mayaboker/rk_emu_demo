"""Pack local spatial coordinates into channels for the patch projection."""


def pack_pixels(image, width, factor):
    _, channels, height, _ = image.shape
    side = width * 16
    start = (height - side) // 2
    region = image[:, :, start : start + side, start : start + side]
    n = side // factor
    return (
        region.reshape(1, channels, n, factor, n, factor)
        .transpose(0, 1, 3, 5, 2, 4)
        .reshape(1, channels * factor**2, n, n)
    )
