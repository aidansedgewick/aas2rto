from __future__ import annotations

import copy
import difflib
import warnings
from collections.abc import Mapping
from logging import getLogger
from typing import Iterable

from aas2rto.exc import (
    ConfigError,
    DeprecatedConfigKeyWarning,
    MissingKeysError,
    MissingKeysWarning,
    UnexpectedKeysError,
    UnexpectedKeysWarning,
)

logger = getLogger("config_utils")


def check_config_keys(
    provided, expected, name: str = None, warn: bool = True
) -> tuple[list, list]:
    if isinstance(provided, dict):
        provided = provided.keys()
    if isinstance(expected, dict):
        expected = expected.keys()
    unexpected_keys = check_unexpected_config_keys(
        provided, expected, name=name, warn=warn
    )
    missing_keys = check_missing_config_keys(provided, expected, name=name, warn=warn)
    return unexpected_keys, missing_keys


def check_unexpected_config_keys(
    provided: Iterable,
    expected: Iterable,
    name: str = None,
    warn: bool = True,
    raise_exc: bool = False,
    exc_class: type[ConfigError] = UnexpectedKeysError,
) -> list:
    if isinstance(provided, dict):
        provided = provided.keys()
    if isinstance(expected, dict):
        expected = expected.keys()

    unexpected_keys = set(provided) - set(expected)
    if len(unexpected_keys) > 0:
        msg = "\033[33;1munexpected keys\033[0m"
        if name is not None:
            msg = msg + f" in {name}"

        keys_str = ", ".join(f"\033[33;1m'{k}'\033[0m" for k in unexpected_keys)
        suggest_str = ""

        print_all_keys = False
        for k in sorted(unexpected_keys):
            suggestions = difflib.get_close_matches(k, expected, cutoff=0.7)
            if suggestions:
                if not suggest_str:
                    suggest_str = "Hints:"
                note = (
                    f"    for '{k}', did you mean "
                    + " or ".join(f"'{s}'" for s in suggestions)
                    + "?\n"
                )
                suggest_str = suggest_str + f"\n {note}"
            else:
                print_all_keys = True

        if print_all_keys:
            all_keys_note = "allowed keys:\n" + "\n".join(
                f"    {k}" for k in sorted(expected)
            )
            suggest_str = suggest_str + all_keys_note

        msg = msg + ":\n    " + keys_str + "\n" + suggest_str

        if raise_exc:  # Raise FIRST, so logs are
            logger.error(msg)
            raise exc_class(msg)
        if warn:
            logger.warning(msg)
            warnings.warn(UnexpectedKeysWarning(msg))
    return list(unexpected_keys)


def check_missing_config_keys(
    provided: Iterable,
    expected: Iterable,
    name: str = None,
    warn: bool = True,
    raise_exc: bool = False,
    exc_class: type[ConfigError] = MissingKeysError,
) -> list:

    if isinstance(provided, dict):
        provided = provided.keys()
    if isinstance(expected, dict):
        expected = expected.keys()

    missing_keys = set(expected) - set(provided)
    if missing_keys:
        msg = "\033[33;1mmissing keys\033[0m"
        if name is not None:
            msg = msg + f" in {name}"
        keys_str = ", ".join(f"\033[33;1m'{k}'\033[0m" for k in missing_keys)
        suggest_str = ""

        print_all_keys = False
        for k in sorted(missing_keys):
            suggestions = difflib.get_close_matches(k, provided, cutoff=0.7)
            if suggestions:
                if not suggest_str:
                    suggest_str = "Hints:"
                note = (
                    f"    for "
                    + " or ".join(f"'{s}'" for s in suggestions)
                    + f" did you mean '{k}'?\n"
                )
                suggest_str = suggest_str + f"\n {note}"
            else:
                print_all_keys = True

        if print_all_keys:
            all_keys_note = "required keys:\n" + "\n".join(
                f"    {k}" for k in sorted(expected)
            )
            suggest_str = suggest_str + all_keys_note

        msg = msg + ":\n    " + keys_str + "\n" + suggest_str
        if raise_exc:
            logger.error(msg)
            raise exc_class(msg)
        if warn:
            logger.warning(msg)
            warnings.warn(MissingKeysWarning(msg))
    return list(missing_keys)


def replace_deprecated_config_keys(
    config: dict, deprecated_keys: dict[str, str], name: str = None
) -> dict:
    """Return a copy of config with each deprecated key renamed to its replacement.

    Warns (DeprecatedConfigKeyWarning) for each deprecated key found.
    Raises ConfigError if both the deprecated key and its replacement are given.
    Does not modify config.

    Parameters
    ----------
    config : dict
    deprecated_keys : dict[str, str]
        {old_key: new_key}
    name : str, optional
        where config is, eg. 'messaging.telegram'. Used in messages.
    """
    location = f" in {name}" if name is not None else ""
    config = dict(config)
    for old_key, new_key in deprecated_keys.items():
        if old_key not in config:
            continue
        if new_key in config:
            msg = f"give only one of '{new_key}' or deprecated '{old_key}'{location}"
            logger.error(msg)
            raise ConfigError(msg)
        msg = f"'{old_key}'{location} is deprecated: rename it to '{new_key}'"
        logger.warning(msg)
        warnings.warn(DeprecatedConfigKeyWarning(msg), stacklevel=2)
        config[new_key] = config.pop(old_key)
    return config


def split_use_flag(config: Mapping | None) -> tuple[bool, dict]:
    """Return (use, other_config): the 'use' value, and a new dict of the other keys.

    Does not modify config. 'use' defaults to True. None (a YAML key with no
    value) is treated as {}.

    Parameters
    ----------
    config : Mapping or None
        eg. one messenger's or publisher's config section.
    """
    other_config = dict(config or {})
    use = other_config.pop("use", True)
    return use, other_config


def merge_config(
    default: Mapping,
    user: Mapping | None,
    name: str = None,
    warn: bool = True,
    raise_exc: bool = False,
    exc_class: type[ConfigError] = UnexpectedKeysError,
    required: Iterable = (),
    missing_exc_class: type[ConfigError] = MissingKeysError,
) -> dict:
    """Return a new dict: a deep copy of default, updated with a deep copy of user.

    The merge is one level deep, like dict.update: a value in user replaces the
    default for that key entirely, also when both values are dicts.
    Neither default nor user is modified, and the result shares no mutable
    values with either.
    Keys in user that are not in default or required are reported by
    check_unexpected_config_keys. Required keys missing from user, or given as
    None (eg. left empty in YAML), always raise missing_exc_class.

    Parameters
    ----------
    default : Mapping
        eg. a class's default_config. May be a MappingProxyType.
    user : Mapping or None
        the user's config section. None (a YAML key with no value) is treated as {}.
    name : str, optional
        where config is, eg. 'query_managers.atlas'. Used in messages.
    warn, raise_exc, exc_class
        passed to check_unexpected_config_keys.
    required : Iterable, optional
        keys with no default, that user must give (not as None).
    missing_exc_class : type[ConfigError]
        raised for missing required keys.
    """
    if user is None:
        user = {}
    if not isinstance(user, Mapping):
        location = f" '{name}'" if name is not None else ""
        msg = f"config{location} should be a mapping, not '{type(user).__name__}'"
        logger.error(msg)
        raise ConfigError(msg)

    default = dict(default)  # deepcopy can't copy a MappingProxyType
    user = dict(user)
    expected = [*default, *required]
    check_unexpected_config_keys(
        user, expected, name=name, warn=warn, raise_exc=raise_exc, exc_class=exc_class
    )
    given = [key for key, value in user.items() if value is not None]
    check_missing_config_keys(
        given, required, name=name, raise_exc=True, exc_class=missing_exc_class
    )
    config = copy.deepcopy(default)
    config.update(copy.deepcopy(user))
    return config
