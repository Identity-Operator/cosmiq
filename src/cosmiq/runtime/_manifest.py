"""The image manifest (contracts R3.6), `cosmiq.image-manifest/1`: what a runtime's image can
import, which the packer checks every import against.

```json
{"format": "cosmiq.image-manifest/1", "image_id": null, "python": "3.12", "cosmiq": "<v>",
 "torch": "<v>", "modules": [...], "stdlib": [...]}
```

`ImageManifest.local()` describes the running interpreter, for `train.local`: it accepts
anything installed on this machine, so a remote run (7b), checked against its image's manifest,
can refuse an import that `train.local` took."""

import importlib.metadata
import sys
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

import torch

from cosmiq._errors import FormatError
from cosmiq._version import __version__

FORMAT = "cosmiq.image-manifest/1"
KEYS = ("format", "image_id", "python", "cosmiq", "torch", "modules", "stdlib")


@dataclass(frozen=True)
class ImageManifest:
    """An image's Python, cosmiq and torch versions, and the top-level names it can import:
    its installed distributions' (`modules`) and the standard library's (`stdlib`)."""

    image_id: str | None
    python: str
    cosmiq: str
    torch: str
    modules: frozenset[str]
    stdlib: frozenset[str]

    @classmethod
    def local(cls) -> "ImageManifest":
        """This interpreter's: `sys.stdlib_module_names` and the top-level names of every
        installed distribution (`importlib.metadata.packages_distributions()`), with cosmiq's."""
        modules = set(importlib.metadata.packages_distributions()) | {"cosmiq"}
        return cls(
            image_id=None,
            python=f"{sys.version_info.major}.{sys.version_info.minor}",
            cosmiq=__version__,
            torch=str(torch.__version__),
            modules=frozenset(modules),
            stdlib=frozenset(sys.stdlib_module_names),
        )

    @classmethod
    def from_json(cls, doc: Mapping[str, Any]) -> "ImageManifest":
        """Check a manifest document (an image's, 7b) and read it. FormatError when it isn't one."""
        if not isinstance(doc, Mapping) or tuple(doc) != KEYS:
            found = list(doc) if isinstance(doc, Mapping) else type(doc).__name__
            raise FormatError(f"an image manifest holds {list(KEYS)} in that order, not {found}")
        if doc["format"] != FORMAT:
            raise FormatError(f"format is {FORMAT!r}, not {doc['format']!r}")
        if doc["image_id"] is not None and not isinstance(doc["image_id"], str):
            raise FormatError("image_id is a string or null")
        for key in ("python", "cosmiq", "torch"):
            if not isinstance(doc[key], str) or not doc[key]:
                raise FormatError(f"{key} is a version string")
        for key in ("modules", "stdlib"):
            names = doc[key]
            if not isinstance(names, list) or not all(isinstance(n, str) and n for n in names):
                raise FormatError(f"{key} is a list of module names")
        return cls(
            image_id=doc["image_id"],
            python=doc["python"],
            cosmiq=doc["cosmiq"],
            torch=doc["torch"],
            modules=frozenset(doc["modules"]),
            stdlib=frozenset(doc["stdlib"]),
        )

    def to_json(self) -> dict[str, Any]:
        """The manifest document, its lists sorted."""
        return {
            "format": FORMAT,
            "image_id": self.image_id,
            "python": self.python,
            "cosmiq": self.cosmiq,
            "torch": self.torch,
            "modules": sorted(self.modules),
            "stdlib": sorted(self.stdlib),
        }

    def has(self, name: str) -> bool:
        """True when the image can import the top-level name `name`."""
        return name in self.modules or name in self.stdlib
