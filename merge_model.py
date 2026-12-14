"""Import alias for previously serialized checkpoints."""
import sys
from modeling import merge_model

sys.modules[__name__] = merge_model
