"""torch's intra-op thread count when cosmiq was imported (0.2.0 C1-e): `emulator._threads`
chooses a count only while torch still has this one, so a torch.set_num_threads after
`import cosmiq` is respected."""

import torch

AT_IMPORT: int = torch.get_num_threads()
