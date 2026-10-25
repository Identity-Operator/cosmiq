import warnings

import pytest

from cosmiq import CosmiqDeprecationWarning
from cosmiq._deprecation import deprecated, deprecation_message


def test_the_warning_is_shown_to_users_by_default() -> None:
    assert issubclass(CosmiqDeprecationWarning, FutureWarning)


def test_message_names_the_versions_and_the_alternative() -> None:
    assert deprecation_message("old", "0.3.0", "0.5.0", "new") == (
        "old is deprecated since cosmiq 0.3.0 and will be removed in 0.5.0. Use new instead."
    )


def test_message_without_an_alternative() -> None:
    assert deprecation_message("old", "0.3.0", "0.5.0", None) == (
        "old is deprecated since cosmiq 0.3.0 and will be removed in 0.5.0."
    )


def test_a_deprecated_function_warns_and_still_runs() -> None:
    @deprecated(since="0.3.0", removal="0.5.0", alternative="add_new")
    def add(a: int, b: int) -> int:
        """Adds two numbers."""
        return a + b

    with pytest.warns(CosmiqDeprecationWarning, match="add is deprecated since cosmiq 0.3.0"):
        assert add(2, b=3) == 5
    assert add.__name__ == "add"
    assert add.__doc__ == "Adds two numbers."


def test_the_warning_points_at_the_caller() -> None:
    @deprecated(since="0.3.0", removal="0.5.0")
    def old() -> None:
        pass

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        old()
    assert caught[0].filename == __file__
