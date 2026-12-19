import json
import os
import pytest
from pathlib import Path

import pandas as pd
import requests

from astropy import units as u
from astropy.coordinates import SkyCoord
from astropy.time import Time

from aas2rto.exc import UnknownTargetWarning
from aas2rto.query_managers.asassn.asassn import (
    AsasSnCredentialError,
    AsasSnQueryManager,
    process_asassn_lightcurve,
)
from aas2rto.query_managers.asassn.asassn_client import AsasSnClient
from aas2rto.query_managers.result import QueryManagerResult
from aas2rto.target import Target
from aas2rto.target_lookup import TargetLookup


# Monkeypatch of requests is in test_aas2rto/unit/query_managers/asassn/conftest.py


class MockSubmitResponse:
    def __init__(self, status_code: int, job_id: str = None):
        self.status_code = status_code
        self.job_id = job_id
        self.reason = "mock"

    def json(self):
        return {"job_id": self.job_id}


def build_compiled_lightcurve(mjd_values: list, mag_values: list) -> pd.DataFrame:
    return pd.DataFrame(
        {"mjd": mjd_values, "mag": mag_values, "tag": ["valid"] * len(mjd_values)}
    )


@pytest.fixture
def asassn_target_lookup(t_fixed: Time):
    """Each target fails exactly one selection filter, except T_good."""
    target_lookup = TargetLookup()
    recent_mjd = t_fixed.mjd - 1.0

    def add_target(target_id: str, score: float = None, lightcurve=None):
        target = Target(target_id, coord=SkyCoord(ra=90.0, dec=-30.0, unit="deg"))
        if score is not None:
            target.update_science_score_history(score, t_fixed)
        target.compiled_lightcurve = lightcurve
        target_lookup.add_target(target)

    add_target("T_good", 10.0, build_compiled_lightcurve([recent_mjd], [15.0]))
    add_target("T_better", 20.0, build_compiled_lightcurve([recent_mjd], [15.0]))
    add_target("T_no_score", None, build_compiled_lightcurve([recent_mjd], [15.0]))
    add_target("T_low_score", -1.0, build_compiled_lightcurve([recent_mjd], [15.0]))
    add_target("T_faint", 10.0, build_compiled_lightcurve([recent_mjd], [19.0]))
    add_target(
        "T_stale", 10.0, build_compiled_lightcurve([t_fixed.mjd - 30.0], [15.0])
    )
    add_target("T_no_lc", 10.0, None)
    return target_lookup


@pytest.fixture
def asassn_qm(asassn_config: dict, asassn_target_lookup: TargetLookup, tmp_path):
    return AsasSnQueryManager(asassn_config, asassn_target_lookup, tmp_path)


##===== Testing starts here =====##


class Test__ProcessAsasSnLightcurve:
    def test__with_data(self, asassn_rows: list):
        # Act
        processed = process_asassn_lightcurve(pd.DataFrame(asassn_rows))

        # Assert
        assert list(processed.columns[:2]) == ["mjd", "jd"]
        assert processed["jd"].iloc[0] == pytest.approx(2460000.5)
        assert processed["mjd"].iloc[0] == pytest.approx(60000.0)

    def test__empty(self):
        # Arrange
        empty_lightcurve = AsasSnClient.get_empty_lightcurve(return_type="pandas")

        # Act
        processed = process_asassn_lightcurve(empty_lightcurve)

        # Assert
        assert processed.empty
        assert "mjd" in processed.columns
        assert "jd" in processed.columns


class Test__Init:
    def test__init(self, asassn_qm: AsasSnQueryManager, tmp_path: Path):
        # Assert
        assert isinstance(asassn_qm.asassn_client, AsasSnClient)
        assert asassn_qm.submitted_jobs == {}
        assert (tmp_path / "asassn/lightcurves").is_dir()
        assert (tmp_path / "asassn/jobs").is_dir()

    def test__missing_credentials_raises(
        self, asassn_target_lookup: TargetLookup, tmp_path: Path
    ):
        # Act
        with pytest.raises(AsasSnCredentialError):
            AsasSnQueryManager({}, asassn_target_lookup, tmp_path)

    def test__missing_forced_key_raises(
        self, asassn_target_lookup: TargetLookup, tmp_path: Path
    ):
        # Arrange
        config = {"credentials": {"token": "v3_token"}}

        # Act
        with pytest.raises(AsasSnCredentialError):
            AsasSnQueryManager(config, asassn_target_lookup, tmp_path)

    def test__reloads_submitted_jobs(
        self,
        asassn_config: dict,
        asassn_target_lookup: TargetLookup,
        tmp_path: Path,
    ):
        # Arrange
        jobs_path = tmp_path / "asassn/jobs"
        jobs_path.mkdir(parents=True)
        with open(jobs_path / "submitted_jobs.json", "w") as f:
            json.dump({"T_good": "J_running00"}, f)

        # Act
        qm = AsasSnQueryManager(asassn_config, asassn_target_lookup, tmp_path)

        # Assert
        assert qm.submitted_jobs == {"T_good": "J_running00"}


class Test__SubmittedJobsFile:
    def test__write_then_read(self, asassn_qm: AsasSnQueryManager):
        # Arrange
        asassn_qm.submitted_jobs = {"T_good": "J_abc"}

        # Act
        asassn_qm.write_submitted_jobs()

        # Assert
        assert asassn_qm.read_submitted_jobs() == {"T_good": "J_abc"}
        temporary_filepath = asassn_qm.get_submitted_jobs_filepath().with_suffix(".tmp")
        assert not temporary_filepath.exists()


class Test__PrepareJobPayload:
    def test__optional_keys_left_out(self, asassn_qm: AsasSnQueryManager):
        # Act
        payload = asassn_qm.prepare_job_payload(asassn_qm.target_lookup["T_good"])

        # Assert
        assert payload == {"ra_deg": 90.0, "dec_deg": pytest.approx(-30.0)}

    def test__optional_keys_sent(self, asassn_qm: AsasSnQueryManager):
        # Arrange
        asassn_qm.config["method"] = "aperture"
        asassn_qm.config["aperture_px"] = 2

        # Act
        payload = asassn_qm.prepare_job_payload(asassn_qm.target_lookup["T_good"])

        # Assert
        assert payload["method"] == "aperture"
        assert payload["aperture_px"] == 2


class Test__SubmitNewJobs:
    def test__submit(self, asassn_qm: AsasSnQueryManager):
        # Act
        submitted, throttled = asassn_qm.submit_new_jobs(["T_good", "T_better"])

        # Assert
        assert submitted == ["T_good", "T_better"]
        assert throttled == []
        assert set(asassn_qm.submitted_jobs.keys()) == set(["T_good", "T_better"])
        assert asassn_qm.read_submitted_jobs() == asassn_qm.submitted_jobs

    def test__skip_already_submitted(self, asassn_qm: AsasSnQueryManager):
        # Arrange
        asassn_qm.submitted_jobs = {"T_good": "J_old"}

        # Act
        submitted, throttled = asassn_qm.submit_new_jobs(["T_good"])

        # Assert
        assert submitted == []
        assert asassn_qm.submitted_jobs == {"T_good": "J_old"}

    def test__server_throttled(
        self, asassn_qm: AsasSnQueryManager, monkeypatch: pytest.MonkeyPatch
    ):
        # Arrange
        responses = iter(
            [
                MockSubmitResponse(AsasSnClient.JOB_SUBMITTED, "J_a"),
                MockSubmitResponse(AsasSnClient.JOB_THROTTLED),
            ]
        )
        monkeypatch.setattr(
            asassn_qm.asassn_client,
            "submit_forced_photom_job",
            lambda data, timeout=None: next(responses),
        )

        # Act
        submitted, throttled = asassn_qm.submit_new_jobs(
            ["T_good", "T_better", "T_faint"]
        )

        # Assert
        assert submitted == ["T_good"]
        assert throttled == ["T_better", "T_faint"]  # No submit after throttle
        assert asassn_qm.server_throttled
        assert asassn_qm.throttled_target_ids == ["T_better", "T_faint"]

    def test__max_submitted(self, asassn_qm: AsasSnQueryManager):
        # Arrange
        asassn_qm.config["max_submitted"] = 1

        # Act
        submitted, throttled = asassn_qm.submit_new_jobs(["T_good", "T_better"])

        # Assert
        assert submitted == ["T_good"]
        assert throttled == ["T_better"]
        assert not asassn_qm.server_throttled

    def test__bad_status_not_submitted(
        self, asassn_qm: AsasSnQueryManager, monkeypatch: pytest.MonkeyPatch
    ):
        # Arrange
        monkeypatch.setattr(
            asassn_qm.asassn_client,
            "submit_forced_photom_job",
            lambda data, timeout=None: MockSubmitResponse(AsasSnClient.JOB_BAD_REQUEST),
        )

        # Act
        submitted, throttled = asassn_qm.submit_new_jobs(["T_good"])

        # Assert
        assert submitted == []
        assert throttled == []
        assert asassn_qm.submitted_jobs == {}

    def test__unknown_target_warns(self, asassn_qm: AsasSnQueryManager):
        # Act
        with pytest.warns(UnknownTargetWarning):
            submitted, throttled = asassn_qm.submit_new_jobs(["T_missing"])

        # Assert
        assert submitted == []

    def test__no_coordinates_skipped(self, asassn_qm: AsasSnQueryManager):
        # Arrange
        asassn_qm.target_lookup["T_good"].coord = None

        # Act
        submitted, throttled = asassn_qm.submit_new_jobs(["T_good"])

        # Assert
        assert submitted == []
        assert asassn_qm.submitted_jobs == {}


class Test__RecoverSubmittedJobs:
    def test__recover(self, asassn_qm: AsasSnQueryManager, deleted_urls: list):
        # Arrange
        asassn_qm.submitted_jobs = {
            "T_good": "J_done00",
            "T_better": "J_running00",
            "T_faint": "J_error00",
            "T_stale": "J_expired00",
            "T_no_lc": "J_no_data00",
        }

        # Act
        finished, ongoing, errors = asassn_qm.recover_submitted_jobs()

        # Assert
        assert set(finished) == set(["T_good", "T_faint", "T_no_lc"])
        assert ongoing == ["T_better"]
        assert errors == ["T_faint"]
        assert asassn_qm.submitted_jobs == {"T_better": "J_running00"}
        assert asassn_qm.read_submitted_jobs() == {"T_better": "J_running00"}

        # Expired job not deleted: the server has already dropped it.
        deleted_job_ids = set(url.split("/")[-1] for url in deleted_urls)
        assert deleted_job_ids == set(["J_done00", "J_error00", "J_no_data00"])

    def test__lightcurve_saved(self, asassn_qm: AsasSnQueryManager):
        # Arrange
        asassn_qm.submitted_jobs = {"T_good": "J_done00"}

        # Act
        asassn_qm.recover_submitted_jobs()

        # Assert
        lightcurve = pd.read_csv(asassn_qm.get_lightcurve_filepath("T_good"))
        assert len(lightcurve) == 3
        assert "mjd" in lightcurve.columns

    def test__no_data_keeps_existing_lightcurve(
        self, asassn_qm: AsasSnQueryManager, asassn_rows: list
    ):
        # Arrange
        lightcurve_filepath = asassn_qm.get_lightcurve_filepath("T_good")
        pd.DataFrame(asassn_rows).to_csv(lightcurve_filepath, index=False)
        os.utime(lightcurve_filepath, (0, 0))
        asassn_qm.submitted_jobs = {"T_good": "J_no_data00"}

        # Act
        asassn_qm.recover_submitted_jobs()

        # Assert
        lightcurve = pd.read_csv(lightcurve_filepath)
        assert len(lightcurve) == 3
        assert lightcurve_filepath.stat().st_mtime > 0  # Re-written: file age reset

    def test__no_delete(self, asassn_qm: AsasSnQueryManager, deleted_urls: list):
        # Arrange
        asassn_qm.submitted_jobs = {"T_good": "J_done00"}

        # Act
        asassn_qm.recover_submitted_jobs(delete_finished_jobs=False)

        # Assert
        assert deleted_urls == []


class Test__SelectLightcurvesToQuery:
    def test__filters_and_order(self, asassn_qm: AsasSnQueryManager, t_fixed: Time):
        # Act
        selected = asassn_qm.select_lightcurves_to_query(t_ref=t_fixed)

        # Assert
        assert selected == ["T_better", "T_good"]  # Highest score first

    def test__recently_updated_skipped(
        self, asassn_qm: AsasSnQueryManager, t_fixed: Time
    ):
        # Arrange
        lightcurve_filepath = asassn_qm.get_lightcurve_filepath("T_good")
        lightcurve_filepath.write_text("mjd,mag\n")
        t_write = t_fixed - 0.5 * u.day
        os.utime(lightcurve_filepath, (t_write.unix, t_write.unix))

        # Act
        selected = asassn_qm.select_lightcurves_to_query(t_ref=t_fixed)

        # Assert
        assert selected == ["T_better"]

    def test__no_targets(self, asassn_config: dict, tmp_path: Path):
        # Arrange
        qm = AsasSnQueryManager(asassn_config, TargetLookup(), tmp_path)

        # Act
        selected = qm.select_lightcurves_to_query()

        # Assert
        assert selected == []


class Test__LoadSingleLightcurve:
    def test__missing(self, asassn_qm: AsasSnQueryManager):
        # Act
        assert asassn_qm.load_single_lightcurve("T_good") is None

    def test__empty_file(self, asassn_qm: AsasSnQueryManager):
        # Arrange
        asassn_qm.get_lightcurve_filepath("T_good").write_text("mjd,mag\n")

        # Act
        assert asassn_qm.load_single_lightcurve("T_good") is None

    def test__load(self, asassn_qm: AsasSnQueryManager, asassn_rows: list):
        # Arrange
        lightcurve_filepath = asassn_qm.get_lightcurve_filepath("T_good")
        pd.DataFrame(asassn_rows).to_csv(lightcurve_filepath, index=False)

        # Act
        lightcurve = asassn_qm.load_single_lightcurve("T_good")

        # Assert
        assert len(lightcurve) == 3


class Test__PerformAllTasks:
    def test__iteration_zero_only_loads(
        self, asassn_qm: AsasSnQueryManager, t_fixed: Time
    ):
        # Act
        result = asassn_qm.perform_all_tasks(iteration=0, t_ref=t_fixed)

        # Assert
        assert isinstance(result, QueryManagerResult)
        assert result.success
        assert asassn_qm.submitted_jobs == {}

    def test__normal_loop(self, asassn_qm: AsasSnQueryManager, t_fixed: Time):
        # Arrange
        asassn_qm.submitted_jobs = {"T_no_lc": "J_done00"}

        # Act
        result = asassn_qm.perform_all_tasks(iteration=1, t_ref=t_fixed)

        # Assert
        assert result.success
        assert set(asassn_qm.submitted_jobs.keys()) == set(["T_good", "T_better"])
        target_data = asassn_qm.target_lookup["T_no_lc"].get_target_data("asassn")
        assert target_data.lightcurve is not None

    def test__throttled_targets_go_first(
        self,
        asassn_qm: AsasSnQueryManager,
        t_fixed: Time,
        monkeypatch: pytest.MonkeyPatch,
    ):
        # Arrange
        asassn_qm.throttled_target_ids = ["T_faint"]
        def mock_submit(data, timeout=None):
            return MockSubmitResponse(AsasSnClient.JOB_SUBMITTED, "J_x")

        monkeypatch.setattr(
            asassn_qm.asassn_client, "submit_forced_photom_job", mock_submit
        )
        asassn_qm.config["max_submitted"] = 1

        # Act
        asassn_qm.perform_all_tasks(iteration=1, t_ref=t_fixed)

        # Assert
        assert list(asassn_qm.submitted_jobs.keys()) == ["T_faint"]
        assert asassn_qm.throttled_target_ids == ["T_better", "T_good"]

    def test__connection_error(
        self,
        asassn_qm: AsasSnQueryManager,
        t_fixed: Time,
        monkeypatch: pytest.MonkeyPatch,
    ):
        # Arrange
        def raise_connection_error(*args, **kwargs):
            raise requests.ConnectionError("no network")

        monkeypatch.setattr(
            asassn_qm, "recover_submitted_jobs", raise_connection_error
        )

        # Act
        result = asassn_qm.perform_all_tasks(iteration=1, t_ref=t_fixed)

        # Assert
        assert not result.success
        assert isinstance(result.exc, requests.ConnectionError)
