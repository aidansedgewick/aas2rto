import pytest
from pathlib import Path
from typing import List

import numpy as np

import pandas as pd

from astropy.time import Time

from aas2rto.lightcurve_compilers import (
    ASASSN_DEFAULT_BADQUAL_MASK,
    DefaultLightcurveCompiler,
    prepare_asassn_data,
    prepare_atlas_data,
    prepare_lsst_data,
    prepare_yse_data,
    prepare_ztf_data,
)
from aas2rto.target import Target
from aas2rto.target_data import TargetData


class Test__PrepZTF:
    def test__prep_ztf(self, ztf_td: TargetData):
        # Act
        processed_ztf = prepare_ztf_data(ztf_td)

        # Assert
        assert isinstance(processed_ztf, pd.DataFrame)
        exp_columns = "mjd mag magerr diffmaglim band tag alert_id source".split()
        assert set(processed_ztf.columns) == set(exp_columns)


class Test__PrepLSST:
    def test__prep_lsst(self, lsst_td: TargetData):
        # Act
        processed_lsst = prepare_lsst_data(lsst_td)

        # Assert
        assert isinstance(processed_lsst, pd.DataFrame)
        exp_columns = "mjd mag magerr diffmaglim band tag alert_id source".split()
        assert set(processed_lsst.columns) == set(exp_columns)

        assert set(processed_lsst["tag"].values) == set(["valid"])

    def test__prep_lsst_tag(self, lsst_td: TargetData):
        # Act
        processed_lsst = prepare_lsst_data(lsst_td, reliability_threshold=0.6)

        # Assert
        assert processed_lsst["tag"].iloc[0] == "badqual"
        assert processed_lsst["tag"].iloc[1] == "badqual"
        assert processed_lsst["tag"].iloc[2] == "valid"
        assert processed_lsst["tag"].iloc[3] == "valid"
        assert processed_lsst["tag"].iloc[4] == "valid"
        assert processed_lsst["tag"].iloc[5] == "valid"


class Test__PrepAtlas:
    def test__prep_atlas(self, atlas_td: TargetData):
        # Act
        result = prepare_atlas_data(atlas_td)

        # Assert
        assert isinstance(result, pd.DataFrame)
        exp_columns = "mjd mag magerr diffmaglim tag band N_exp source".split()
        set(result.columns) == set(exp_columns)
        assert len(result) == 5

        assert np.isclose(result["mjd"].iloc[0] - 60000.0, 0.005)
        assert result["N_exp"].iloc[0] == 2
        assert result["tag"].iloc[0] == "upperlim"
        assert result["band"].iloc[0] == "atlaso"

        assert np.isclose(result["mjd"].iloc[1] - 60000.0, 1.00)
        assert result["N_exp"].iloc[1] == 1
        assert result["tag"].iloc[1] == "valid"
        assert result["band"].iloc[1] == "atlasc"

        assert np.isclose(result["mjd"].iloc[2] - 60000.0, 1.005)
        assert result["N_exp"].iloc[2] == 4
        assert result["tag"].iloc[2] == "valid"
        assert result["band"].iloc[2] == "atlaso"

        assert np.isclose(result["mjd"].iloc[3] - 60000.0, 2.00)
        assert result["N_exp"].iloc[3] == 2
        assert result["tag"].iloc[3] == "valid"
        assert result["band"].iloc[3] == "atlasc"

        assert np.isclose(result["mjd"].iloc[4] - 60000.0, 3.00)
        assert result["N_exp"].iloc[4] == 3
        assert result["tag"].iloc[4] == "valid"
        assert result["band"].iloc[4] == "atlasc"
        assert np.isclose(result["mag"].iloc[4], 18.0, atol=0.1)  # weights ok.

    def test__no_average(self, atlas_td: TargetData):
        # Act
        result = prepare_atlas_data(atlas_td, average_epochs=False)

        # Assert
        assert len(result) == 12


class Test__PrepYSE:
    def test__prep_yse(self, yse_td: TargetData):
        # Act
        result = prepare_yse_data(yse_td, use_all_sources=True)

        # Assert
        assert isinstance(result, pd.DataFrame)
        assert len(result) == 5
        exp_columns = "mjd mag magerr tag band source".split()
        assert set(result.columns) == set(exp_columns)

        assert result["band"].iloc[0] == "ps1::g"  # column correctly mapped...
        assert result["band"].iloc[1] == "ps1::r"
        assert result["band"].iloc[2] == "uvot::uvw1"  #  3rd row dq 'BAD' is ignored.

    def test__not_all_sources(self, yse_td: TargetData):
        # Act
        result = prepare_yse_data(yse_td, use_all_sources=False)

        # Assert
        assert isinstance(result, pd.DataFrame)
        assert len(result) == 3

        assert result["band"].iloc[0] == "ps1::g"
        assert result["band"].iloc[1] == "ps1::r"
        assert result["band"].iloc[2] == "ps1::g"  #  3rd row dq 'BAD' has been ignored.

    def test__additional_sources(self, yse_td: TargetData):
        # Act
        result = prepare_yse_data(
            yse_td, use_all_sources=False, additional_sources="swift"
        )

        # Assert
        assert isinstance(result, pd.DataFrame)
        assert len(result) == 4

        assert result["band"].iloc[0] == "ps1::g"
        assert result["band"].iloc[1] == "ps1::r"
        assert result["band"].iloc[2] == "uvot::uvw1"  #  3rd row dq 'BAD' is ignored.


ASASSN_DATA_PATH = Path(__file__).parent / "data/asassn_goto26mpa_subtraction.csv"


@pytest.fixture
def asassn_td():
    """Four nights of ASAS-SN images (qual 4 = IMAGE_NOT_GOOD,
    1024 = POOR_ZP_FIT, both in the default mask):
      night 0: 3 good images, 1 mJy +/- 0.1   -> valid
      night 1: 2 good images, 0.1 mJy +/- 0.1 -> upper limit
      night 2: 2 flagged images, 2 mJy        -> badqual (all flagged)
      night 3: 1 good 1 mJy, 1 flagged 5 mJy  -> valid, flagged one left out
    """
    rows = [
        (60000.10, 1.0, 0.1, 0),
        (60000.11, 1.0, 0.1, 0),
        (60000.12, 1.0, 0.1, 0),
        (60001.10, 0.1, 0.1, 0),
        (60001.11, 0.1, 0.1, 0),
        (60002.10, 2.0, 0.1, 4),
        (60002.11, 2.0, 0.1, 4),
        (60003.10, 1.0, 0.1, 0),
        (60003.11, 5.0, 0.1, 1024),
    ]
    lightcurve = pd.DataFrame(rows, columns=["mjd", "flux(mJy)", "flux_err", "qual"])
    return TargetData(lightcurve=lightcurve)


@pytest.fixture
def asassn_real_td():
    """A real 'subtraction' job (GOTO26mpa, a supernova), 69 images."""
    return TargetData(lightcurve=pd.read_csv(ASASSN_DATA_PATH))


class Test__PrepAsasSn:
    def test__nightly_average(self, asassn_td: TargetData):
        # Act
        result = prepare_asassn_data(asassn_td)

        # Assert
        assert list(result["tag"]) == ["valid", "upperlim", "badqual", "valid"]
        assert list(result["N_exp"]) == [3, 2, 2, 1]
        assert set(result["band"]) == set(["asassng"])
        assert set(result["source"]) == set(["asassn"])

    def test__weighted_mean_flux(self, asassn_td: TargetData):
        # Act
        night = prepare_asassn_data(asassn_td).iloc[0]

        # Assert
        combined_fluxerr = 0.1 / np.sqrt(3)
        assert night["mjd"] == pytest.approx(60000.11)
        assert night["mag"] == pytest.approx(16.4)  # 1 mJy
        assert night["magerr"] == pytest.approx(1.0857362 * combined_fluxerr)
        assert night["diffmaglim"] == pytest.approx(
            16.4 - 2.5 * np.log10(5 * combined_fluxerr)
        )

    def test__flagged_image_left_out(self, asassn_td: TargetData):
        # Act
        night = prepare_asassn_data(asassn_td).iloc[3]

        # Assert
        assert night["mag"] == pytest.approx(16.4)  # Not pulled bright by 5 mJy

    def test__no_mask(self, asassn_td: TargetData):
        # Act
        result = prepare_asassn_data(asassn_td, badqual_mask=0)

        # Assert
        assert list(result["tag"]) == ["valid", "upperlim", "valid", "valid"]
        assert result["N_exp"].iloc[3] == 2

    def test__no_average(self, asassn_td: TargetData):
        # Act
        result = prepare_asassn_data(asassn_td, average_epochs=False)

        # Assert
        assert len(result) == 9
        assert set(result["N_exp"]) == set([1])
        assert list(result["tag"].iloc[3:5]) == ["upperlim", "upperlim"]

    def test__window_splits_visits(self, asassn_td: TargetData):
        # Arrange: a second visit to night 0, 0.3 days later.
        lightcurve = asassn_td.lightcurve.copy()
        lightcurve.loc[2, "mjd"] = 60000.42

        # Act
        default_window = prepare_asassn_data(TargetData(lightcurve=lightcurve))
        narrow_window = prepare_asassn_data(
            TargetData(lightcurve=lightcurve), rolling_window=0.1
        )

        # Assert
        assert len(default_window) == 4
        assert len(narrow_window) == 5

    def test__empty(self):
        # Act
        result = prepare_asassn_data(TargetData(lightcurve=pd.DataFrame()))

        # Assert
        assert result.empty
        assert "mjd" in result.columns

    def test__default_mask(self):
        # Assert: NEGATIVE_PIXEL (0x10) is normal in difference images.
        assert not ASASSN_DEFAULT_BADQUAL_MASK & 0x10
        assert ASASSN_DEFAULT_BADQUAL_MASK & 0x8  # SUBTRACTION_FAILED


class Test__PrepAsasSnRealData:
    def test__per_image_matches_asassn(self, asassn_real_td: TargetData):
        # Act
        result = prepare_asassn_data(asassn_real_td, average_epochs=False)

        # Assert: our 5-sigma cut gives ASAS-SN's non-detections (mag_err=99.99).
        raw = asassn_real_td.lightcurve
        is_upperlim = (result["tag"] == "upperlim").to_numpy()
        assert list(is_upperlim) == list((raw["mag_err"] > 99).to_numpy())
        detected = ~is_upperlim
        mag_difference = result["mag"][detected] - raw["mag"][detected]
        assert np.allclose(mag_difference, 0.0, atol=2e-3)
        assert np.allclose(result["diffmaglim"], raw["Limit"], atol=2e-2)

    def test__nightly_points(self, asassn_real_td: TargetData):
        # Act
        result = prepare_asassn_data(asassn_real_td)

        # Assert: one point per night, as on the ASAS-SN website.
        assert len(result) == 18
        assert (result["tag"] != "upperlim").all()  # Rise detected nightly
        assert result["N_exp"].sum() < 69  # Flagged images left out
        peak = result.loc[result["mag"].idxmin()]
        assert peak["mag"] == pytest.approx(15.65, abs=0.02)
        assert peak["mjd"] == pytest.approx(61378.6, abs=0.1)


class Test__DefaultLCCompiler:

    def test__class_init(self):
        # Act
        lc_compiler = DefaultLightcurveCompiler()

        # Assert
        assert hasattr(lc_compiler, "__name__")

    def test__only_ztf(
        self,
        lc_compiler: DefaultLightcurveCompiler,
        basic_target: Target,
        ztf_td: TargetData,
        t_fixed: Time,
    ):
        # Arrange
        basic_target.target_data["ztf"] = ztf_td

        # Act
        result = lc_compiler(basic_target, t_ref=t_fixed)

        # Assert
        assert isinstance(result, pd.DataFrame)
        assert len(result) == 14
        assert set(result["source"].values) == set(["ztf"])

    def test__ztf_priority(
        self,
        lc_compiler: DefaultLightcurveCompiler,
        basic_target: Target,
        ztf_td: TargetData,
        t_fixed: Time,
    ):
        # Arrange
        basic_target.target_data["alerce_ztf"] = ztf_td

        # Act
        result = lc_compiler(basic_target, t_ref=t_fixed)

        # Assert
        assert isinstance(result, pd.DataFrame)
        assert len(result) == 14
        assert set(result["source"].values) == set(["ztf"])

    def test__only_atlas(
        self,
        lc_compiler: DefaultLightcurveCompiler,
        basic_target: Target,
        atlas_td: TargetData,
        t_fixed: Time,
    ):
        # Arrange
        basic_target.target_data["atlas"] = atlas_td

        # Act
        result = lc_compiler(basic_target, t_ref=t_fixed)

        # Assert
        assert isinstance(result, pd.DataFrame)
        assert len(result) == 5
        assert set(result["source"].values) == set(["atlas"])

    def test__atlas_no_average(
        self,
        basic_target: Target,
        atlas_td: TargetData,
        t_fixed: Time,
    ):
        # Arrange
        lcc = DefaultLightcurveCompiler(atlas_average_epochs=False)
        basic_target.target_data["atlas"] = atlas_td

        # Act
        result = lcc(basic_target, t_ref=t_fixed)

        # Assert
        assert isinstance(result, pd.DataFrame)
        assert len(result) == 12
        assert set(result["source"].values) == set(["atlas"])

    def test__only_yse(
        self,
        lc_compiler: DefaultLightcurveCompiler,
        basic_target: Target,
        yse_td: TargetData,
        t_fixed: Time,
    ):
        # Arrange
        basic_target.target_data["yse"] = yse_td

        # Act
        result = lc_compiler(basic_target, t_ref=t_fixed)

        # Assert
        assert isinstance(result, pd.DataFrame)
        assert len(result) == 5  # dq BAD in 3rd row ignored
        assert set(result["source"].values) == set(["yse", "swift", "unknown"])

    def test__only_asassn(
        self,
        lc_compiler: DefaultLightcurveCompiler,
        basic_target: Target,
        asassn_td: TargetData,
        t_fixed: Time,
    ):
        # Arrange
        basic_target.target_data["asassn"] = asassn_td

        # Act
        result = lc_compiler(basic_target, t_ref=t_fixed)

        # Assert
        assert len(result) == 4
        assert set(result["band"].values) == set(["asassng"])

    def test__asassn_options(
        self, basic_target: Target, asassn_td: TargetData, t_fixed: Time
    ):
        # Arrange
        lc_compiler = DefaultLightcurveCompiler(
            asassn_average_epochs=False, asassn_badqual_mask=0
        )
        basic_target.target_data["asassn"] = asassn_td

        # Act
        result = lc_compiler(basic_target, t_ref=t_fixed)

        # Assert
        assert len(result) == 9
        assert "badqual" not in set(result["tag"])

    def test__all_data(
        self,
        lc_compiler: DefaultLightcurveCompiler,
        basic_target: Target,
        ztf_td: TargetData,
        atlas_td: TargetData,
        yse_td: TargetData,
        t_fixed: Time,
    ):
        # Arrange
        basic_target.target_data["ztf"] = ztf_td
        basic_target.target_data["atlas"] = atlas_td
        basic_target.target_data["yse"] = yse_td

        # Act
        result = lc_compiler(basic_target, t_ref=t_fixed)

        # Assert
        assert isinstance(result, pd.DataFrame)
        assert len(result) == 24  # 14 ztf + 5 atlas ave + 5 yse (exl. bad)
        assert set(result["source"].values) == set(
            ["yse", "swift", "atlas", "ztf", "unknown"]
        )
