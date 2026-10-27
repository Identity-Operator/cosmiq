from tools.api_snapshot import collect, expected, public_modules, read_snapshot, skipped


def test_the_public_api_matches_its_snapshot() -> None:
    # On failure: review the change, then regenerate the file in the pinned environment:
    # tools/linux.sh uv run python -m tools.api_snapshot --update. Where an extra is missing
    # (PennyLane on the Intel Mac), its subpackage's lines are left out of the comparison.
    assert collect() == expected(read_snapshot(), skipped())


def test_names_from_private_modules_are_not_public() -> None:
    modules = public_modules()
    assert "cosmiq.gradients" in modules
    assert all(not part.startswith("_") for module in modules for part in module.split("."))
