import tensorflow as tf


def prepare_image(data: bytes, size: tuple[int, int]) -> tf.Tensor:
    image = tf.io.decode_image(data, channels=1, expand_animations=False)
    return tf.image.resize(image, size, method="bilinear") / 255.0
