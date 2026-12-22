"""Shared neural training recipe; baseline model definitions remain unchanged."""

NEURAL_TRAINING_PROFILE = "neural-wd0-v1"
DEFAULT_WEIGHT_DECAY = 0.0
DEFAULT_BATCH_SIZE = 8
DEFAULT_LEARNING_RATE = 0.001
DEFAULT_RUN_TAG = "augmented_v1_padding_v2_wd0"


def training_profile(weight_decay):
    return NEURAL_TRAINING_PROFILE if weight_decay == DEFAULT_WEIGHT_DECAY else "neural-custom"
