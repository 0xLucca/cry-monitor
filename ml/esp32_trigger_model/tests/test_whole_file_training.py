import unittest

import numpy as np
import tensorflow as tf

from esp32_trigger.data import _extract_windows
from esp32_trigger.training import FileLevelModel


class WholeFileTrainingTest(unittest.TestCase):
    def test_windowing_covers_the_end_of_a_long_recording(self):
        audio = tf.range(35_200, dtype=tf.float32)

        windows = _extract_windows(audio, target_samples=16_000, hop_samples=8_000).numpy()

        self.assertEqual(windows.shape, (4, 16_000))
        self.assertEqual(windows[0, 0], 0)
        self.assertEqual(windows[-1, 0], 19_200)
        self.assertEqual(windows[-1, -1], 35_199)

    def test_file_score_ignores_padded_batch_windows(self):
        inputs = tf.keras.Input(shape=(2,))
        outputs = tf.keras.layers.Dense(
            1,
            activation="sigmoid",
            kernel_initializer="ones",
            bias_initializer="zeros",
        )(inputs)
        window_model = tf.keras.Model(inputs, outputs)
        file_model = FileLevelModel(window_model)

        windows = tf.constant([[[1.0, 0.0], [0.0, 0.0], [100.0, 100.0]]])
        mask = tf.constant([[True, True, False]])

        score = file_model((windows, mask), training=False).numpy()

        np.testing.assert_allclose(score, [[1.0 / (1.0 + np.exp(-1.0))]], rtol=1e-6)

    def test_linear_softmax_uses_all_valid_windows(self):
        inputs = tf.keras.Input(shape=(1,))
        outputs = tf.keras.layers.Lambda(lambda value: value)(inputs)
        window_model = tf.keras.Model(inputs, outputs)
        file_model = FileLevelModel(window_model, aggregation="linear_softmax")

        windows = tf.constant([[[0.2], [0.8], [100.0]]], dtype=tf.float32)
        mask = tf.constant([[True, True, False]])

        score = file_model((windows, mask), training=False).numpy()

        expected = (0.2**2 + 0.8**2) / (0.2 + 0.8)
        np.testing.assert_allclose(score, [[expected]], rtol=1e-6)


if __name__ == "__main__":
    unittest.main()
