from cosmiq.conventions import CONVENTIONS


def test_the_state_order_puts_atom_zero_first() -> None:
    assert "atom 0 is the most significant bit" in CONVENTIONS.state_order
    assert CONVENTIONS.version == "1"  # a new meaning, none changed (D32)
