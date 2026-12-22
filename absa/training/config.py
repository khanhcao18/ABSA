"""Shared neural training recipe; baseline model definitions remain unchanged."""

NEURAL_TRAINING_PROFILE = "neural-wd0-v1"
DEFAULT_WEIGHT_DECAY = 0.0
DEFAULT_BATCH_SIZE = 8
DEFAULT_LEARNING_RATE = 3e-4
DEFAULT_PATIENCE = 5
DEFAULT_RUN_TAG = "augmented_v1_padding_v2_wd0_lr3e4_es5"


def training_profile(weight_decay):
    return NEURAL_TRAINING_PROFILE if weight_decay == DEFAULT_WEIGHT_DECAY else "neural-custom"
