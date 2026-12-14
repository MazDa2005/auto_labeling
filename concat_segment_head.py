"""Import alias for previously serialized checkpoints."""
import sys
from modeling import concat_segment_head

sys.modules[__name__] = concat_segment_head
