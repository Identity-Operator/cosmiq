"""Deprecations, as CONTRIBUTING.md's deprecation policy describes them.

A public name is deprecated for at least one minor release before it is removed. While it
is deprecated, using it emits CosmiqDeprecationWarning, which says since when, when it
goes, and what to use instead. The name also goes in api/deprecated.txt, which the CI
removal check reads.

A combination of parameters that a later release will refuse warns the same way, from the
release before. It is listed in the release notes' deprecations section, not in
api/deprecated.txt, which lists names only.
"""

import functools
import warnings
from collections.abc import Callable
from typing import ParamSpec, TypeVar

P = ParamSpec("P")
R = TypeVar("R")


class CosmiqDeprecationWarning(FutureWarning):
    """Something public that a later cosmiq release removes or refuses: a name that will be
    removed, or a combination of parameters that will be refused.

    A FutureWarning rather than a DeprecationWarning, so users see it by default and not
    only their test runners. It is not a UserWarning: a filter on UserWarning doesn't catch
    it.
    """


def deprecation_message(name: str, since: str, removal: str, alternative: str | None) -> str:
    """The text every deprecation warning uses."""
    message = f"{name} is deprecated since cosmiq {since} and will be removed in {removal}."
    if alternative:
        message += f" Use {alternative} instead."
    return message


def deprecated(
    since: str, removal: str, alternative: str | None = None
) -> Callable[[Callable[P, R]], Callable[P, R]]:
    """Marks a function or method as deprecated.

    Calling it warns with CosmiqDeprecationWarning and then runs it unchanged.
    """

    def decorate(func: Callable[P, R]) -> Callable[P, R]:
        message = deprecation_message(func.__qualname__, since, removal, alternative)

        @functools.wraps(func)
        def wrapper(*args: P.args, **kwargs: P.kwargs) -> R:
            warnings.warn(message, CosmiqDeprecationWarning, stacklevel=2)
            return func(*args, **kwargs)

        return wrapper

    return decorate
