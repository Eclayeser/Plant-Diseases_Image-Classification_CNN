"""Extend the baseline CNN with dropout or batch normalisation."""

from leafapp.config import DEFAULT_IMAGE_SIZE, NUM_CLASSES
from leafapp.models import cnn


class RegularisedCNN(cnn.BasicCNN):
    """Reuse the baseline CNN with one regularisation option."""

    def __init__(
        self,
        num_classes=NUM_CLASSES,
        channels=cnn.DEFAULT_CHANNELS,
        image_size=DEFAULT_IMAGE_SIZE,
        *,
        regularisation,
        dropout_p=cnn.DEFAULT_DROPOUT_P,
        pooling=cnn.DEFAULT_POOLING,
    ):
        if regularisation not in {"dropout", "batchnorm"}:
            raise ValueError("regularisation must be 'dropout' or 'batchnorm'")
        if regularisation == "dropout" and not 0 <= dropout_p < 1:
            raise ValueError("dropout_p must be at least 0 and less than 1")

        self._regularisation = regularisation
        self._dropout_p = dropout_p
        super().__init__(
            num_classes=num_classes,
            channels=channels,
            image_size=image_size,
            pooling=pooling,
        )

    def make_block(self, in_ch, out_ch):
        return cnn.conv_block(
            in_ch,
            out_ch,
            regularisation=self._regularisation,
            dropout_p=self._dropout_p,
        )
