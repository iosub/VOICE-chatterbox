import logging

import perth


logger = logging.getLogger(__name__)


def build_watermarker():
    watermarker_cls = getattr(perth, "PerthImplicitWatermarker", None)
    if callable(watermarker_cls):
        return watermarker_cls()

    logger.warning(
        "PerthImplicitWatermarker is unavailable; falling back to DummyWatermarker."
    )
    return perth.DummyWatermarker()