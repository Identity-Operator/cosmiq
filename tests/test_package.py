from importlib.metadata import version

import cosmiq


def test_version_matches_the_installed_metadata() -> None:
    assert cosmiq.__version__ == version("cosmiq")


def test_top_level_exports() -> None:
    assert set(cosmiq.__all__) == {"CosmiqDeprecationWarning", "__version__"}
