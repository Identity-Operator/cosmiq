from importlib.metadata import version

import cosmiq


def test_version_matches_the_installed_metadata() -> None:
    assert cosmiq.__version__ == version("cosmiq")


def test_every_exported_name_exists() -> None:
    # The full list is guarded by api/public_api.txt (tests/test_public_api.py).
    assert {"__version__", "CosmiqDeprecationWarning", "AnalogProgram"} <= set(cosmiq.__all__)
    for name in cosmiq.__all__:
        assert hasattr(cosmiq, name), name
