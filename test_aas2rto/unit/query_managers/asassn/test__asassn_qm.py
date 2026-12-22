import json
import os
import stat
import time
import pytest
from pathlib import Path

import pandas as pd
import requests

from astropy import units as u
from astropy.coordinates import SkyCoord
from astropy.time import Time

from aas2rto.exc import (
    ConfigError,
    ConfigWarning,
    MissingKeysError,
    UnknownTargetWarning,
)
from aas2rto.query_managers.asassn.asassn import (
    AsasSnCredentialError,
    AsasSnQueryManager,
    parse_file_permissions,
    process_asassn_lightcurve,
)
from aas2rto.query_managers.asassn.asassn_client import AsasSnClient, AsasSnSubmission
from aas2rto.query_managers.result import QueryManagerResult
from aas2rto.target import Target
from aas2rto.target_lookup import TargetLookup


# MockAsasSnServer is in test_aas2rto/unit/query_managers/asassn/conftest.py


def build_compiled_lightcurve(mjd_values: list, mag_values: list) -> pd.DataFrame:
    return pd.DataFrame(
        {"mjd": mjd_values, "mag": mag_values, "tag": ["valid"] * len(mjd_values)}
    )


def build_job_info(job_id: str) -> dict:
    return {"job_id": job_id, "access_key": f"access_{job_id}"}


@pytest.fixture
def asassn_target_lookup(t_fixed: Time):
    """Each target fails exactly one selection filter, except T_good and T_better."""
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


@pytest.fixture
def asassn_lightcurve(asassn_columns: list, asassn_rows: list) -> pd.DataFrame:
    return process_asassn_lightcurve(pd.DataFrame(asassn_rows, columns=asassn_columns))


def mock_submissions(qm: AsasSnQueryManager, monkeypatch, submission_list: list):
    submissions = iter(submission_list)
    monkeypatch.setattr(
        qm.asassn_client,
        "submit_forced_photom_job",
        lambda job_parameters, idempotency_key=None: next(submissions),
    )


##===== Testing starts here =====##


class Test__ProcessAsasSnLightcurve:
    def test__with_data(self, asassn_columns: list, asassn_rows: list):
        # Act
        processed = process_asassn_lightcurve(
            pd.DataFrame(asassn_rows, columns=asassn_columns)
        )

        # Assert
        assert processed.columns[0] == "mjd"
        assert processed["mjd"].iloc[0] == pytest.approx(61364.39565)

    def test__empty(self):
        # Arrange
        empty_lightcurve = AsasSnClient.get_empty_lightcurve(return_type="pandas")

        # Act
        processed = process_asassn_lightcurve(empty_lightcurve)

        # Assert
        assert processed.empty
        assert "mjd" in processed.columns


class Test__Init:
    def test__init(self, asassn_qm: AsasSnQueryManager, tmp_path: Path):
        # Assert
        assert isinstance(asassn_qm.asassn_client, AsasSnClient)
        assert asassn_qm.asassn_client.timeout == 90.0
        assert asassn_qm.submitted_jobs == {}
        assert (tmp_path / "asassn/lightcurves").is_dir()
        assert (tmp_path / "asassn/jobs").is_dir()

    def test__missing_credentials_raises(
        self, asassn_target_lookup: TargetLookup, tmp_path: Path
    ):
        # Act
        with pytest.raises(MissingKeysError):
            AsasSnQueryManager({}, asassn_target_lookup, tmp_path)

    def test__missing_api_token_raises(
        self, asassn_target_lookup: TargetLookup, tmp_path: Path
    ):
        # Arrange
        config = {"credentials": {"forced_key": "old_style_key"}}

        # Act
        with pytest.raises(AsasSnCredentialError):
            AsasSnQueryManager(config, asassn_target_lookup, tmp_path)

    def test__reloads_submitted_jobs(
        self, asassn_config: dict, asassn_target_lookup: TargetLookup, tmp_path: Path
    ):
        # Arrange
        jobs_path = tmp_path / "asassn/jobs"
        jobs_path.mkdir(parents=True)
        with open(jobs_path / "submitted_jobs.json", "w") as f:
            json.dump({"T_good": build_job_info("J_running00")}, f)

        # Act
        qm = AsasSnQueryManager(asassn_config, asassn_target_lookup, tmp_path)

        # Assert
        assert qm.submitted_jobs == {"T_good": build_job_info("J_running00")}


class Test__SubmittedJobsFile:
    def test__write_then_read(self, asassn_qm: AsasSnQueryManager):
        # Arrange
        asassn_qm.submitted_jobs = {"T_good": build_job_info("J_abc")}

        # Act
        asassn_qm.write_submitted_jobs()

        # Assert
        assert asassn_qm.read_submitted_jobs() == {"T_good": build_job_info("J_abc")}
        temporary_filepath = asassn_qm.get_submitted_jobs_filepath().with_suffix(".tmp")
        assert not temporary_filepath.exists()

    def test__owner_only(self, asassn_qm: AsasSnQueryManager):
        # Act
        asassn_qm.write_submitted_jobs()

        # Assert: holds access keys.
        file_mode = asassn_qm.get_submitted_jobs_filepath().stat().st_mode
        assert stat.S_IMODE(file_mode) == 0o600

    def test__configured_permissions(self, asassn_qm: AsasSnQueryManager):
        # Arrange
        asassn_qm.submitted_jobs_file_permissions = 0o640

        # Act
        asassn_qm.write_submitted_jobs()

        # Assert
        file_mode = asassn_qm.get_submitted_jobs_filepath().stat().st_mode
        assert stat.S_IMODE(file_mode) == 0o640

    def test__umask_does_not_reduce_permissions(self, asassn_qm: AsasSnQueryManager):
        # Arrange
        asassn_qm.submitted_jobs_file_permissions = 0o664
        old_umask = os.umask(0o022)

        # Act
        try:
            asassn_qm.write_submitted_jobs()
        finally:
            os.umask(old_umask)

        # Assert
        file_mode = asassn_qm.get_submitted_jobs_filepath().stat().st_mode
        assert stat.S_IMODE(file_mode) == 0o664

    def test__leftover_temporary_file(self, asassn_qm: AsasSnQueryManager):
        # Arrange: a crash left a world-readable .tmp behind.
        temporary_filepath = asassn_qm.get_submitted_jobs_filepath().with_suffix(".tmp")
        temporary_filepath.write_text("{}")
        os.chmod(temporary_filepath, 0o644)

        # Act
        asassn_qm.write_submitted_jobs()

        # Assert
        file_mode = asassn_qm.get_submitted_jobs_filepath().stat().st_mode
        assert stat.S_IMODE(file_mode) == 0o600

    def test__bad_permissions_fail_at_init(
        self, asassn_config: dict, asassn_target_lookup: TargetLookup, tmp_path: Path
    ):
        # Arrange
        asassn_config["submitted_jobs_file_permissions"] = 600  # Not quoted

        # Act
        with pytest.raises(ConfigError):
            AsasSnQueryManager(asassn_config, asassn_target_lookup, tmp_path)


class Test__ParseFilePermissions:
    @pytest.mark.parametrize(
        "permissions, expected",
        [("600", 0o600), ("0600", 0o600), ("0o640", 0o640), ("0O400", 0o400)],
    )
    def test__valid(self, permissions: str, expected: int):
        # Assert
        assert parse_file_permissions(permissions) == expected

    @pytest.mark.parametrize(
        "permissions",
        [600, 0o600, "999", "4755", "6000", "60", "200", "abc", ""],
    )
    def test__invalid_raises(self, permissions):
        # Act
        with pytest.raises(ConfigError):
            parse_file_permissions(permissions)

    @pytest.mark.parametrize("permissions", ["620", "602", "666"])
    def test__writable_by_others_warns(self, permissions: str):
        # Act
        with pytest.warns(ConfigWarning):
            parse_file_permissions(permissions)


class Test__PrepareJobParameters:
    def test__first_query(self, asassn_qm: AsasSnQueryManager):
        # Act
        job_parameters = asassn_qm.prepare_job_parameters(
            asassn_qm.target_lookup["T_good"]
        )

        # Assert
        assert job_parameters == {
            "ra_deg": 90.0,
            "dec_deg": pytest.approx(-30.0),
            "method": "subtraction",
            "last_days": 30.0,
        }

    def test__requery_from_existing_start(
        self, asassn_qm: AsasSnQueryManager, asassn_lightcurve: pd.DataFrame
    ):
        # Arrange
        target = asassn_qm.target_lookup["T_good"]
        target.get_target_data("asassn").add_lightcurve(asassn_lightcurve)

        # Act
        job_parameters = asassn_qm.prepare_job_parameters(target)

        # Assert
        assert "last_days" not in job_parameters
        assert job_parameters["jd_min"] == pytest.approx(2461364.89565 - 1e-3)

    def test__aperture_sent(self, asassn_qm: AsasSnQueryManager):
        # Arrange
        asassn_qm.config["aperture_px"] = 2.0

        # Act
        job_parameters = asassn_qm.prepare_job_parameters(
            asassn_qm.target_lookup["T_good"]
        )

        # Assert
        assert job_parameters["aperture_px"] == 2.0


class Test__SubmitNewJobs:
    def test__submit(self, asassn_qm: AsasSnQueryManager, mock_asassn_server):
        # Arrange
        mock_asassn_server.next_job_id = "J_running00"

        # Act
        submitted, throttled = asassn_qm.submit_new_jobs(["T_good"])

        # Assert
        assert submitted == ["T_good"]
        assert throttled == []
        assert asassn_qm.submitted_jobs == {"T_good": build_job_info("J_running00")}
        assert asassn_qm.read_submitted_jobs() == asassn_qm.submitted_jobs
        assert asassn_qm.pending_idempotency_keys == {}

    def test__skip_already_submitted(self, asassn_qm: AsasSnQueryManager):
        # Arrange
        asassn_qm.submitted_jobs = {"T_good": build_job_info("J_old")}

        # Act
        submitted, throttled = asassn_qm.submit_new_jobs(["T_good"])

        # Assert
        assert submitted == []
        assert asassn_qm.submitted_jobs == {"T_good": build_job_info("J_old")}

    def test__server_throttled(
        self, asassn_qm: AsasSnQueryManager, monkeypatch: pytest.MonkeyPatch
    ):
        # Arrange
        submission_list = [
            AsasSnSubmission(201, "key_a", job_id="J_a", access_key="access_J_a"),
            AsasSnSubmission(429, "key_b", error="too_many_jobs", retry_after=60.0),
        ]
        mock_submissions(asassn_qm, monkeypatch, submission_list)

        # Act
        submitted, throttled = asassn_qm.submit_new_jobs(
            ["T_good", "T_better", "T_faint"]
        )

        # Assert
        assert submitted == ["T_good"]
        assert throttled == ["T_better", "T_faint"]  # No submit after throttle
        assert asassn_qm.server_throttled
        assert asassn_qm.submit_not_before > time.time() + 50.0

    def test__waits_for_retry_after(self, asassn_qm: AsasSnQueryManager):
        # Arrange
        asassn_qm.submit_not_before = time.time() + 60.0

        # Act
        submitted, throttled = asassn_qm.submit_new_jobs(["T_good"])

        # Assert
        assert submitted == []
        assert throttled == ["T_good"]

    def test__max_submitted(self, asassn_qm: AsasSnQueryManager, mock_asassn_server):
        # Arrange
        asassn_qm.config["max_submitted"] = 1

        # Act
        submitted, throttled = asassn_qm.submit_new_jobs(["T_good", "T_better"])

        # Assert
        assert submitted == ["T_good"]
        assert throttled == ["T_better"]
        assert not asassn_qm.server_throttled

    def test__bad_request_not_submitted(
        self, asassn_qm: AsasSnQueryManager, mock_asassn_server
    ):
        # Arrange
        mock_asassn_server.submit_status_code = 400

        # Act
        submitted, throttled = asassn_qm.submit_new_jobs(["T_good"])

        # Assert
        assert submitted == []
        assert throttled == []
        assert asassn_qm.submitted_jobs == {}

    def test__timeout_keeps_idempotency_key(
        self,
        asassn_qm: AsasSnQueryManager,
        mock_asassn_server,
        monkeypatch: pytest.MonkeyPatch,
    ):
        # Arrange: the server makes the job, but the reply never arrives.
        server_post = mock_asassn_server.post

        def post_then_time_out(*args, **kwargs):
            server_post(*args, **kwargs)
            raise requests.exceptions.ReadTimeout("slow")

        monkeypatch.setattr("requests.post", post_then_time_out)

        # Act
        asassn_qm.submit_new_jobs(["T_good"])
        monkeypatch.setattr("requests.post", server_post)
        submitted, throttled = asassn_qm.submit_new_jobs(["T_good"])

        # Assert
        first_key, second_key = (
            payload["idempotency_key"]
            for payload in mock_asassn_server.submitted_payloads
        )
        assert first_key == second_key  # So the server returns the same job
        assert submitted == ["T_good"]
        assert asassn_qm.pending_idempotency_keys == {}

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


class Test__DailyAllowance:
    def test__read_images_left(self, asassn_qm: AsasSnQueryManager, mock_asassn_server):
        # Arrange
        mock_asassn_server.status_data["limits"]["fixed_part_charge"] = 500

        # Act
        images_left_today = asassn_qm.read_images_left_today()

        # Assert
        assert images_left_today == 99000
        assert asassn_qm.fixed_part_charge == 500

    @pytest.mark.parametrize("status_key, value", [("open", False), ("paused", True)])
    def test__closed_or_paused(
        self, asassn_qm: AsasSnQueryManager, mock_asassn_server, status_key, value
    ):
        # Arrange
        mock_asassn_server.status_data[status_key] = value

        # Assert
        assert asassn_qm.read_images_left_today() == 0

    def test__status_http_error(self, asassn_qm: AsasSnQueryManager, mock_asassn_server):
        # Arrange
        mock_asassn_server.status_code = 503

        # Assert
        assert asassn_qm.read_images_left_today() == 0

    def test__no_images_left_field(
        self, asassn_qm: AsasSnQueryManager, mock_asassn_server
    ):
        # Arrange
        mock_asassn_server.status_data["caller"] = {}

        # Assert
        assert asassn_qm.read_images_left_today() == 0

    def test__stop_when_allowance_used(
        self, asassn_qm: AsasSnQueryManager, mock_asassn_server
    ):
        # Arrange: enough for two jobs' fixed charge, not three.
        mock_asassn_server.status_data["caller"]["images_left_today"] = 1000
        asassn_target_ids = ["T_good", "T_better", "T_faint"]

        # Act
        submitted, throttled = asassn_qm.submit_new_jobs(asassn_target_ids)

        # Assert
        assert submitted == ["T_good", "T_better"]
        assert throttled == ["T_faint"]  # First in line tomorrow
        assert len(mock_asassn_server.submitted_payloads) == 2

    def test__closed_service_submits_nothing(
        self, asassn_qm: AsasSnQueryManager, mock_asassn_server
    ):
        # Arrange
        mock_asassn_server.status_data["open"] = False

        # Act
        submitted, throttled = asassn_qm.submit_new_jobs(["T_good"])

        # Assert
        assert submitted == []
        assert throttled == ["T_good"]
        assert mock_asassn_server.submitted_payloads == []

    def test__no_status_request_without_candidates(
        self, asassn_qm: AsasSnQueryManager, monkeypatch: pytest.MonkeyPatch
    ):
        # Arrange
        def fail_status():
            raise AssertionError("status should not be requested")

        monkeypatch.setattr(
            asassn_qm.asassn_client, "get_forced_photom_status", fail_status
        )

        # Act
        submitted, throttled = asassn_qm.submit_new_jobs([])

        # Assert
        assert submitted == []


def rename_target(target_lookup: TargetLookup, old_id: str, new_id: str) -> Target:
    """As TNS matching does: add the new name to alt_ids, then make it the id."""
    target = target_lookup[old_id]
    target.alt_ids["tns"] = new_id
    target.target_id = new_id
    target_lookup.update_target_id_mappings()
    return target


class Test__RenamedTargets:
    def test__job_rekeyed(self, asassn_qm: AsasSnQueryManager):
        # Arrange
        asassn_qm.submitted_jobs = {"T_good": build_job_info("J_running00")}
        rename_target(asassn_qm.target_lookup, "T_good", "SN 2026abc")

        # Act
        asassn_qm.update_submitted_job_ids()

        # Assert
        assert asassn_qm.submitted_jobs == {"SN 2026abc": build_job_info("J_running00")}

    def test__pending_idempotency_key_rekeyed(self, asassn_qm: AsasSnQueryManager):
        # Arrange
        asassn_qm.pending_idempotency_keys = {"T_good": "key_abc"}
        rename_target(asassn_qm.target_lookup, "T_good", "SN 2026abc")

        # Act
        asassn_qm.update_submitted_job_ids()

        # Assert
        assert asassn_qm.pending_idempotency_keys == {"SN 2026abc": "key_abc"}

    def test__merged_targets_keep_current_job(self, asassn_qm: AsasSnQueryManager):
        # Arrange: T_good is renamed to T_better's id, as if merged.
        asassn_qm.submitted_jobs = {
            "T_good": build_job_info("J_old"),
            "T_better": build_job_info("J_kept"),
        }
        target = asassn_qm.target_lookup["T_good"]
        target.target_id = "T_better"
        asassn_qm.target_lookup.id_mapping["T_good"] = "T_better"

        # Act
        asassn_qm.update_submitted_job_ids()

        # Assert
        assert asassn_qm.submitted_jobs == {"T_better": build_job_info("J_kept")}

    def test__no_duplicate_submit_after_rename(
        self, asassn_qm: AsasSnQueryManager, mock_asassn_server
    ):
        # Arrange
        asassn_qm.submitted_jobs = {"T_good": build_job_info("J_running00")}
        rename_target(asassn_qm.target_lookup, "T_good", "SN 2026abc")

        # Act
        submitted, throttled = asassn_qm.submit_new_jobs(["SN 2026abc", "T_good"])

        # Assert
        assert submitted == []
        assert mock_asassn_server.submitted_payloads == []

    def test__recovered_under_new_id(self, asassn_qm: AsasSnQueryManager):
        # Arrange
        asassn_qm.submitted_jobs = {"T_good": build_job_info("J_done00")}
        rename_target(asassn_qm.target_lookup, "T_good", "SN 2026abc")

        # Act
        finished, ongoing, errors = asassn_qm.recover_submitted_jobs()

        # Assert
        assert finished == ["SN 2026abc"]
        assert asassn_qm.get_lightcurve_filepath("SN 2026abc").exists()
        assert not asassn_qm.get_lightcurve_filepath("T_good").exists()

    def test__lightcurve_file_moved_on_load(
        self, asassn_qm: AsasSnQueryManager, asassn_lightcurve: pd.DataFrame
    ):
        # Arrange
        asassn_lightcurve.to_csv(asassn_qm.get_lightcurve_filepath("T_good"), index=False)
        rename_target(asassn_qm.target_lookup, "T_good", "SN 2026abc")

        # Act
        lightcurve = asassn_qm.load_single_lightcurve("SN 2026abc")

        # Assert
        assert len(lightcurve) == 3
        assert asassn_qm.get_lightcurve_filepath("SN 2026abc").exists()
        assert not asassn_qm.get_lightcurve_filepath("T_good").exists()

    def test__file_age_checked_after_rename(
        self, asassn_qm: AsasSnQueryManager, t_fixed: Time
    ):
        # Arrange: a fresh file under the old name means "recently updated".
        old_filepath = asassn_qm.get_lightcurve_filepath("T_good")
        old_filepath.write_text("mjd,mag\n")
        t_write = t_fixed - 0.5 * u.day
        os.utime(old_filepath, (t_write.unix, t_write.unix))
        rename_target(asassn_qm.target_lookup, "T_good", "SN 2026abc")

        # Act
        selected = asassn_qm.select_lightcurves_to_query(t_ref=t_fixed)

        # Assert
        assert selected == ["T_better"]  # Not re-queried just for the rename


class Test__RecoverSubmittedJobs:
    def test__recover(self, asassn_qm: AsasSnQueryManager, mock_asassn_server):
        # Arrange
        asassn_qm.submitted_jobs = {
            "T_good": build_job_info("J_done00"),
            "T_better": build_job_info("J_running00"),
            "T_faint": build_job_info("J_failed00"),
            "T_stale": build_job_info("J_expired00"),
            "T_no_lc": build_job_info("J_no_data00"),
        }

        # Act
        finished, ongoing, errors = asassn_qm.recover_submitted_jobs()

        # Assert
        assert set(finished) == set(["T_good", "T_faint", "T_no_lc"])
        assert ongoing == ["T_better"]
        assert errors == ["T_faint"]
        assert asassn_qm.submitted_jobs == {"T_better": build_job_info("J_running00")}
        assert asassn_qm.read_submitted_jobs() == asassn_qm.submitted_jobs
        assert mock_asassn_server.cancelled_urls == []  # Finished jobs not cancelled

    def test__lightcurve_saved(self, asassn_qm: AsasSnQueryManager):
        # Arrange
        asassn_qm.submitted_jobs = {"T_good": build_job_info("J_done00")}

        # Act
        asassn_qm.recover_submitted_jobs()

        # Assert
        lightcurve = pd.read_csv(asassn_qm.get_lightcurve_filepath("T_good"))
        assert len(lightcurve) == 3
        assert lightcurve["mjd"].iloc[0] == pytest.approx(61364.39565)

    def test__no_data_keeps_existing_lightcurve(
        self, asassn_qm: AsasSnQueryManager, asassn_lightcurve: pd.DataFrame
    ):
        # Arrange
        lightcurve_filepath = asassn_qm.get_lightcurve_filepath("T_good")
        asassn_lightcurve.to_csv(lightcurve_filepath, index=False)
        os.utime(lightcurve_filepath, (0, 0))
        asassn_qm.submitted_jobs = {"T_good": build_job_info("J_no_data00")}

        # Act
        asassn_qm.recover_submitted_jobs()

        # Assert
        lightcurve = pd.read_csv(lightcurve_filepath)
        assert len(lightcurve) == 3
        assert lightcurve_filepath.stat().st_mtime > 0  # Re-written: file age reset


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
        # Assert
        assert asassn_qm.load_single_lightcurve("T_good") is None

    def test__empty_file(self, asassn_qm: AsasSnQueryManager):
        # Arrange
        asassn_qm.get_lightcurve_filepath("T_good").write_text("mjd,mag\n")

        # Assert
        assert asassn_qm.load_single_lightcurve("T_good") is None

    def test__load(self, asassn_qm: AsasSnQueryManager, asassn_lightcurve: pd.DataFrame):
        # Arrange
        lightcurve_filepath = asassn_qm.get_lightcurve_filepath("T_good")
        asassn_lightcurve.to_csv(lightcurve_filepath, index=False)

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

    def test__normal_loop(
        self, asassn_qm: AsasSnQueryManager, t_fixed: Time, mock_asassn_server
    ):
        # Arrange
        asassn_qm.submitted_jobs = {"T_no_lc": build_job_info("J_done00")}
        mock_asassn_server.next_job_id = "J_running00"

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
        asassn_qm.config["max_submitted"] = 1
        submission = AsasSnSubmission(201, "key_x", job_id="J_x", access_key="access_J_x")
        mock_submissions(asassn_qm, monkeypatch, [submission])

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

        monkeypatch.setattr(asassn_qm, "recover_submitted_jobs", raise_connection_error)

        # Act
        result = asassn_qm.perform_all_tasks(iteration=1, t_ref=t_fixed)

        # Assert
        assert not result.success
        assert isinstance(result.exc, requests.ConnectionError)
