"""Shared augmented-data BERT recipe, separate from historical Experiment 1B runs."""

DEFAULT_TRAIN = "experiments/splits/augmented_v1/train.csv"
DEFAULT_DEV = "experiments/splits/augmented_v1/dev.csv"
DEFAULT_DATA_MANIFEST = "experiments/splits/augmented_v1/manifest.json"
DEFAULT_LEARNING_RATE = 3e-4
DEFAULT_PATIENCE = 5
DEFAULT_EPOCHS = 20
DEFAULT_RUN_TAG = "augmented_v1_lr3e4_es5"
SHARED_MODELS = ("phobert", "bamibert")
