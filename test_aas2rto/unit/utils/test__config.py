import warnings
from types import MappingProxyType

import pytest

from aas2rto.exc import (
    ConfigError,
    DeprecatedConfigKeyWarning,
    MissingKeysError,
    MissingRequiredConfigKeyError,
    UnexpectedKeysError,
    UnexpectedKeysWarning,
    UnknownQueryManagerError,
)
from aas2rto.utils.config import (
    merge_config,
    replace_deprecated_config_keys,
    split_use_flag,
)


class Test__SplitUseFlag:
    def test__use_false(self):
        # Act
        use, other_config = split_use_flag({"use": False, "token": "abc"})

        # Assert
        assert use is False
        assert other_config == {"token": "abc"}

    def test__use_defaults_true(self):
        # Act
        use, other_config = split_use_flag({"token": "abc"})

        # Assert
        assert use is True
        assert other_config == {"token": "abc"}

    def test__none_is_empty(self):
        # Act
        use, other_config = split_use_flag(None)

        # Assert
        assert use is True
        assert other_config == {}

    def test__config_not_modified(self):
        # Arrange
        config = {"use": False, "token": "abc"}

        # Act
        use, other_config = split_use_flag(config)
        other_config["token"] = "xyz"

        # Assert
        assert config == {"use": False, "token": "abc"}


class Test__ReplaceDeprecatedConfigKeys:
    def test__no_deprecated_keys_unchanged(self):
        # Arrange
        config = {"admins": [1], "token": "abc"}

        # Act
        new_config = replace_deprecated_config_keys(config, {"sudoers": "admins"})

        # Assert
        assert new_config == config

    def test__deprecated_key_renamed(self):
        # Arrange
        config = {"sudoers": [1], "token": "abc"}

        # Act
        with pytest.warns(DeprecatedConfigKeyWarning, match="'sudoers'"):
            new_config = replace_deprecated_config_keys(config, {"sudoers": "admins"})

        # Assert
        assert new_config == {"admins": [1], "token": "abc"}

    def test__input_not_modified(self):
        # Arrange
        config = {"sudoers": [1]}

        # Act
        with pytest.warns(DeprecatedConfigKeyWarning):
            replace_deprecated_config_keys(config, {"sudoers": "admins"})

        # Assert
        assert config == {"sudoers": [1]}

    def test__both_keys_raises(self):
        # Arrange
        config = {"sudoers": [1], "admins": [2]}

        # Act
        with pytest.raises(ConfigError):
            replace_deprecated_config_keys(config, {"sudoers": "admins"})

    def test__warning_shown_by_default(self):
        # FutureWarning subclass: not filtered out like DeprecationWarning.
        assert issubclass(DeprecatedConfigKeyWarning, FutureWarning)


class Test__MergeConfig:
    def test__user_values_override_defaults(self):
        # Arrange
        default = {"a": 1, "b": 2}
        user = {"b": 20}

        # Act
        config = merge_config(default, user)

        # Assert
        assert config == {"a": 1, "b": 20}

    def test__none_gives_defaults(self):
        # Arrange
        default = {"a": 1}
        user = None

        # Act
        config = merge_config(default, user)

        # Assert
        assert config == {"a": 1}

    def test__default_not_modified(self):
        # Arrange
        default = {"a": 1, "nested": {"x": 1}}
        user = {"a": 10}

        # Act
        config = merge_config(default, user)
        config["nested"]["x"] = 100

        # Assert
        assert default == {"a": 1, "nested": {"x": 1}}

    def test__user_not_modified(self):
        # Arrange
        default = {"a": 1, "nested": {"x": 1}}
        user = {"nested": {"x": 2}}

        # Act
        config = merge_config(default, user)
        config["nested"]["x"] = 200
        config["a"] = 100

        # Assert
        assert user == {"nested": {"x": 2}}

    def test__nested_default_not_shared_between_merges(self):
        # Arrange
        default = {"topics": ["t1"]}
        user = {}

        # Act
        config1 = merge_config(default, user)
        config2 = merge_config(default, user)
        config1["topics"].append("t2")

        # Assert
        assert config2["topics"] == ["t1"]

    def test__nested_dict_replaced_not_merged(self):
        # Arrange
        default = {"kafka": {"group_id": None, "topics": ["t1"]}}
        user = {"kafka": {"topics": ["t2"]}}

        # Act
        config = merge_config(default, user)

        # Assert
        assert config == {"kafka": {"topics": ["t2"]}}

    def test__mappingproxy_default(self):
        # Arrange
        default = MappingProxyType({"a": 1, "nested": {"x": 1}})
        user = {"a": 10}

        # Act
        config = merge_config(default, user)

        # Assert
        assert config == {"a": 10, "nested": {"x": 1}}
        assert isinstance(config, dict)

    def test__unexpected_key_warns(self):
        # Arrange
        default = {"a": 1}
        user = {"b": 2}

        # Act
        with pytest.warns(UnexpectedKeysWarning, match="'b'"):
            config = merge_config(default, user, name="test")

        # Assert
        assert config == {"a": 1, "b": 2}

    def test__unexpected_key_raises(self):
        # Arrange
        default = {"a": 1}
        user = {"b": 2}

        # Act
        with pytest.raises(UnexpectedKeysError):
            merge_config(default, user, raise_exc=True)

    def test__unexpected_key_custom_exc_class(self):
        # Arrange
        default = {"a": 1}
        user = {"b": 2}

        # Act
        with pytest.raises(UnknownQueryManagerError):
            merge_config(
                default, user, raise_exc=True, exc_class=UnknownQueryManagerError
            )

    @pytest.mark.parametrize("user", [[1, 2], "abc", 1])
    def test__not_a_mapping_raises(self, user):
        # Arrange
        default = {"a": 1}

        # Act
        with pytest.raises(ConfigError, match="should be a mapping"):
            merge_config(default, user, name="test")

    def test__required_key_given(self):
        # Arrange
        default = {"a": 1}
        user = {"token": "abc"}

        # Act
        config = merge_config(default, user, required=("token",))

        # Assert
        assert config == {"a": 1, "token": "abc"}

    def test__missing_required_raises(self):
        # Arrange
        default = {"a": 1}
        user = {}

        # Act
        with pytest.raises(MissingKeysError, match="token"):
            merge_config(default, user, required=("token",))

    def test__required_none_counts_as_missing(self):
        # Arrange
        default = {"a": 1}
        user = {"token": None}

        # Act
        with pytest.raises(MissingKeysError, match="token"):
            merge_config(default, user, required=("token",))

    def test__missing_required_custom_exc_class(self):
        # Arrange
        default = {"a": 1}
        user = {}

        # Act
        with pytest.raises(MissingRequiredConfigKeyError):
            merge_config(
                default,
                user,
                required=("token",),
                missing_exc_class=MissingRequiredConfigKeyError,
            )

    def test__required_not_unexpected(self):
        # Arrange
        default = {"a": 1}
        user = {"token": "abc"}

        # Act
        with warnings.catch_warnings():
            warnings.simplefilter("error", UnexpectedKeysWarning)
            config = merge_config(default, user, required=("token",))

        # Assert
        assert config == {"a": 1, "token": "abc"}
