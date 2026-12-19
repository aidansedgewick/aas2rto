import numpy as np
import pytest

import sncosmo

from aas2rto.modeling import sncosmo_bandpasses
from aas2rto.modeling.sncosmo_bandpasses import (
    BANDPASS_ALIASES,
    load_bandpass_alias,
    register_bandpass_aliases,
)


@pytest.fixture
def source_bandpass():
    """Registered under a test name, so nothing is downloaded."""
    wave = np.array([4000.0, 4500.0, 5000.0, 5500.0])
    bandpass = sncosmo.Bandpass(wave, [0.0, 1.0, 1.0, 0.0], name="test_source_band")
    sncosmo.register(bandpass, "test_source_band", force=True)
    return bandpass


class Test__BandpassAliases:
    def test__asassn_is_sdss_g(self):
        # Assert
        assert BANDPASS_ALIASES["asassng"] == "sdssg"

    def test__load_alias(self, source_bandpass: sncosmo.Bandpass):
        # Act
        alias = load_bandpass_alias("test_source_band", name="test_alias_band")

        # Assert
        assert alias.name == "test_alias_band"
        assert np.allclose(alias.wave, source_bandpass.wave)
        assert np.allclose(alias.trans, source_bandpass.trans)

    def test__register_twice(
        self, source_bandpass: sncosmo.Bandpass, monkeypatch: pytest.MonkeyPatch
    ):
        # Arrange
        monkeypatch.setattr(
            sncosmo_bandpasses,
            "BANDPASS_ALIASES",
            {"test_alias_band": "test_source_band"},
        )

        # Act
        register_bandpass_aliases()
        register_bandpass_aliases()  # No AlreadyRegistered error

        # Assert
        alias = sncosmo.get_bandpass("test_alias_band")
        assert alias.wave_eff == pytest.approx(source_bandpass.wave_eff)

    def test__registered_on_import(self):
        # Act
        import aas2rto.modeling.sncosmo_salt  # Registers on import

        # Assert: a loader exists, though the curve isn't loaded until used.
        # Private sncosmo API: get_bandpass('asassng') would download sdssg.
        registry = sncosmo.registry._get_registry(sncosmo.Bandpass)
        assert "asassng" in [name for name, version in registry._loaders]
