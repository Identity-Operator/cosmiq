"""The PennyLane plugin (Stage 3; docs/pennylane.md): the device "cosmiq.emulator" and the
`RydbergEvolution` operation. Needs the extra, `pip install "cosmiq[pennylane]"`.

`import cosmiq` never imports this package (or PennyLane); PennyLane finds the device through
its `pennylane.plugins` entry point.
"""

from cosmiq.pennylane._device import EmulatorDevice
from cosmiq.pennylane._operation import RydbergEvolution

__all__ = ["EmulatorDevice", "RydbergEvolution"]
