from tools.api_snapshot import collect, read_snapshot


def test_the_public_api_matches_its_snapshot() -> None:
    # On failure: review the change, then run python -m tools.api_snapshot --update.
    assert collect() == read_snapshot()


def test_names_from_private_modules_are_not_public() -> None:
    modules = {name.rsplit(".", 1)[0] for name in collect()}
    assert all(not part.startswith("_") for module in modules for part in module.split("."))
