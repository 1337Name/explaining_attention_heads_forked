from .entity_tracking import ENTITY_TRACKING_LLAMA7B, ENTITY_TRACKING_PAIRS_LLAMA7B
from .ioi import IOI_GPT2, IOI_PAIRS_GPT2
from .task import Node, Task
from .tinystories import TINYSTORIES_GPT2

TASKS: dict[str, Task] = {t.name: t for t in (TINYSTORIES_GPT2, IOI_GPT2, IOI_PAIRS_GPT2, ENTITY_TRACKING_LLAMA7B,
                                              ENTITY_TRACKING_PAIRS_LLAMA7B)}
