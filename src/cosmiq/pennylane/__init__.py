"""The PennyLane plugin (Stages 3 and 4b; docs/pennylane.md): the devices "cosmiq.emulator"
(this machine) and "cosmiq.remote" (your own box, through a `cq.remote` session), and the
`RydbergEvolution` operation. Needs the extra, `pip install "cosmiq[pennylane]"`.

`import cosmiq` never imports this package (or PennyLane); PennyLane finds the devices through
their `pennylane.plugins` entry points.
"""

from cosmiq.pennylane._device import EmulatorDevice
from cosmiq.pennylane._operation import RydbergEvolution
from cosmiq.pennylane._remote import RemoteDevice

__all__ = ["EmulatorDevice", "RemoteDevice", "RydbergEvolution"]
