###==================== Exceptions ====================###

# === Base exceptions


class ConfigError(Exception):
    """Inherits from Exception.
    All config-related Exceptions should inherit from this class"""

    pass


class TargetError(Exception):
    pass


class RecoveryFileError(Exception):
    """A recovery file could not be read (too small, invalid JSON, not a dict),
    or there was none to read."""

    pass


class RegistrationError(Exception):
    """Inherits from Exception.
    All registry-related Exceptions (QueryManagers, Publishers) should inherit
    from this class"""

    pass


# === Config exceptions


class BadKafkaConfigError(ConfigError):
    pass


class MissingKeysError(ConfigError):
    pass


class MissingRequiredConfigKeyError(ConfigError):
    pass


class UnexpectedKeysError(ConfigError):
    pass


class UnknownPublisherError(UnexpectedKeysError):
    pass


class UnknownQueryManagerError(UnexpectedKeysError):
    pass


# === Registration exceptions


class AlreadyRegisteredError(RegistrationError):
    pass


# === Target exceptions


class MissingCoordinatesError(TargetError):
    pass


class MissingDateError(TargetError):
    pass


class MissingTargetIdError(TargetError):
    pass


class NotATargetError(TargetError):
    pass


### ==================== Warnings ==================== ###

# === Base warnings


class ConfigWarning(UserWarning):
    pass


class TargetWarning(UserWarning):
    pass


# === Config warnings


class MissingKeysWarning(ConfigWarning):
    pass


class UnexpectedKeysWarning(ConfigWarning):
    pass


class DeprecatedConfigKeyWarning(ConfigWarning, FutureWarning):
    """FutureWarning, not DeprecationWarning: DeprecationWarning is hidden by default
    outside __main__, and these are meant for whoever writes the config."""

    pass


# === Target/data warnings


class DuplicateDataWarning(TargetWarning):
    pass


class InvalidEphemWarning(TargetWarning):
    pass


class MissingEphemInfoWarning(TargetWarning):
    pass


class MissingCompiledLightcurveWarning(TargetWarning):
    pass


class SettingLightcurveDirectlyWarning(TargetWarning):
    pass


class UnknownPhotometryTagWarning(TargetWarning):
    pass


class UnknownTargetWarning(TargetWarning):
    pass


# === Misc warnings


class MissingColumnWarning(UserWarning):
    pass


class MissingFileWarning(UserWarning):
    pass


class MissingMediaWarning(UserWarning):
    pass


class UnknownObservatoryWarning(UserWarning):
    pass
