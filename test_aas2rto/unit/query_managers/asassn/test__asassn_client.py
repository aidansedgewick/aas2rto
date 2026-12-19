import pytest

import pandas as pd

from astropy.table import Table

from aas2rto.query_managers.asassn.asassn_client import (
    AsasSnClient,
    AsasSnClientWarning,
    AsasSnJobResult,
    AsasSnJobStatus,
)


# Monkeypatch of requests is in test_aas2rto/unit/query_managers/asassn/conftest.py


@pytest.fixture
def asassn_client(asassn_forced_key: str):
    return AsasSnClient(asassn_forced_key)


##===== Testing starts here =====##


class Test__InitClass:
    def test__asassn_client_init(self, asassn_forced_key: str):
        # Act
        client = AsasSnClient(asassn_forced_key)

        # Assert
        assert client.forced_key == asassn_forced_key
        assert client.headers["X-Forced-Key"] == asassn_forced_key


class Test__AsasSnClientStatics:
    def test__build_headers(self):
        # Act
        headers = AsasSnClient.build_asassn_headers("my_key")

        # Assert
        assert set(headers.keys()) == set(["X-Forced-Key", "Accept"])
        assert "Authorization" not in headers  # Not the v3 bearer token

    def test__raise_return_type(self):
        # Act
        with pytest.raises(ValueError):
            AsasSnClient.check_return_type("bad_type")


class Test__EmptyLC:
    def test__empty_lc_pandas(self):
        # Act
        lc = AsasSnClient.get_empty_lightcurve(return_type="pandas")

        # Assert
        assert isinstance(lc, pd.DataFrame)
        assert lc.empty
        assert set(lc.columns) == set(AsasSnClient.lightcurve_columns)

    def test__empty_lc_astropy(self):
        # Act
        lc = AsasSnClient.get_empty_lightcurve(return_type="astropy")

        # Assert
        assert isinstance(lc, Table)
        assert len(lc) == 0
        assert set(lc.columns) == set(AsasSnClient.lightcurve_columns)

    def test__empty_lc_records(self):
        # Act
        lc = AsasSnClient.get_empty_lightcurve(return_type="records")

        # Assert
        assert lc == []


class Test__ProcessJobData:
    def test__return_pandas(self, asassn_rows: list):
        # Act
        lc = AsasSnClient.process_job_data(asassn_rows, return_type="pandas")

        # Assert
        assert isinstance(lc, pd.DataFrame)
        assert len(lc) == 3
        assert "bjd" in lc.columns

    def test__return_astropy(self, asassn_rows: list):
        # Act
        lc = AsasSnClient.process_job_data(asassn_rows, return_type="astropy")

        # Assert
        assert isinstance(lc, Table)
        assert len(lc) == 3

    def test__return_records(self, asassn_rows: list):
        # Act
        lc = AsasSnClient.process_job_data(asassn_rows, return_type="records")

        # Assert
        assert lc == asassn_rows

    def test__bad_return_type_raises(self, asassn_rows: list):
        # Act
        with pytest.raises(ValueError):
            AsasSnClient.process_job_data(asassn_rows, return_type="blah")


class Test__ForcedPhotomStatus:
    def test__get_status(self, asassn_client: AsasSnClient):
        # Act
        status = asassn_client.get_forced_photom_status()

        # Assert
        assert status == {"open": True, "images_remaining": 1000}


class Test__SubmitJob:
    def test__submit_job(self, asassn_client: AsasSnClient):
        # Arrange
        data = dict(ra_deg=90.0, dec_deg=-30.0)

        # Act
        response = asassn_client.submit_forced_photom_job(data)

        # Assert
        assert response.status_code == AsasSnClient.JOB_SUBMITTED
        assert response.sent_json == data  # Sent as a JSON body, not form data
        assert response.timeout == AsasSnClient.asassn_default_timeout

    def test__unknown_key_warns(self, asassn_client: AsasSnClient):
        # Arrange
        data = dict(ra_deg=90.0, dec_deg=-30.0, weird_kwarg=100.0)

        # Act
        with pytest.warns(AsasSnClientWarning):
            asassn_client.submit_forced_photom_job(data)

    def test__throttle(self, asassn_client: AsasSnClient):
        # Arrange
        data = dict(ra_deg=90.0, dec_deg=-30.0, method="throttle")

        # Act
        response = asassn_client.submit_forced_photom_job(data)

        # Assert
        assert response.status_code == AsasSnClient.JOB_THROTTLED


class Test__RecoverJobData:
    def test__still_running(self, asassn_client: AsasSnClient):
        # Act
        result = asassn_client.recover_job_data("J_running00")

        # Assert
        assert isinstance(result, AsasSnJobResult)
        assert result.job_status == AsasSnJobStatus.SUBMITTED_NOT_FINISHED
        assert not result.job_status.is_finished
        assert result.lightcurve is None
        assert result.images_done == 10
        assert result.images_total == 50

    def test__default_return_type_is_pandas(self, asassn_client: AsasSnClient):
        # Act
        result = asassn_client.recover_job_data("J_done00")

        # Assert
        assert isinstance(result.lightcurve, pd.DataFrame)

    def test__success_pandas(self, asassn_client: AsasSnClient):
        # Act
        result = asassn_client.recover_job_data("J_done00", return_type="pandas")

        # Assert
        assert result.job_status == AsasSnJobStatus.RETURNED_WITH_DATA
        assert result.http_code == 200
        assert isinstance(result.lightcurve, pd.DataFrame)
        assert len(result.lightcurve) == 3
        assert result.images_done == 50

    def test__success_astropy(self, asassn_client: AsasSnClient):
        # Act
        result = asassn_client.recover_job_data("J_done00", return_type="astropy")

        # Assert
        assert result.job_status == AsasSnJobStatus.RETURNED_WITH_DATA
        assert isinstance(result.lightcurve, Table)
        assert len(result.lightcurve) == 3

    def test__no_data_has_lightcurve_columns(self, asassn_client: AsasSnClient):
        # Act
        result = asassn_client.recover_job_data("J_no_data00", return_type="astropy")

        # Assert
        assert result.job_status == AsasSnJobStatus.RETURNED_WITHOUT_DATA
        assert isinstance(result.lightcurve, Table)
        assert len(result.lightcurve) == 0
        assert set(result.lightcurve.columns) == set(AsasSnClient.lightcurve_columns)

    def test__job_error(self, asassn_client: AsasSnClient):
        # Act
        result = asassn_client.recover_job_data("J_error00")

        # Assert
        assert result.job_status == AsasSnJobStatus.RETURNED_WITH_ERROR
        assert result.error_message == "source too bright"
        assert isinstance(result.lightcurve, pd.DataFrame)
        assert result.lightcurve.empty

    def test__expired_on_poll(self, asassn_client: AsasSnClient):
        # Act
        result = asassn_client.recover_job_data("J_expired00")

        # Assert
        assert result.job_status == AsasSnJobStatus.EXPIRED
        assert result.job_status.should_resubmit
        assert result.http_code == AsasSnClient.JOB_RESULT_EXPIRED
        assert result.lightcurve is None

    def test__expired_on_result(self, asassn_client: AsasSnClient):
        # Act
        result = asassn_client.recover_job_data("J_result_expired00")

        # Assert
        assert result.job_status == AsasSnJobStatus.EXPIRED
        assert result.http_code == AsasSnClient.JOB_RESULT_EXPIRED

    def test__http_error_on_poll(self, asassn_client: AsasSnClient):
        # Act
        result = asassn_client.recover_job_data("J_throttle00")

        # Assert
        assert result.job_status == AsasSnJobStatus.RETURNED_WITH_ERROR
        assert result.http_code == AsasSnClient.JOB_THROTTLED
        assert result.error_message.startswith("429")
        assert result.lightcurve.empty

    def test__bad_return_type_raises(self, asassn_client: AsasSnClient):
        # Act
        with pytest.raises(ValueError):
            asassn_client.recover_job_data("J_done00", return_type="blah")

    def test__delete_finished(
        self, asassn_client: AsasSnClient, deleted_urls: list
    ):
        # Act
        asassn_client.recover_job_data("J_done00", delete_finished=True)

        # Assert
        assert deleted_urls == [f"{AsasSnClient.asassn_forced_jobs_url}/J_done00"]

    def test__no_delete_by_default(
        self, asassn_client: AsasSnClient, deleted_urls: list
    ):
        # Act
        asassn_client.recover_job_data("J_done00")

        # Assert
        assert deleted_urls == []


class Test__DeleteJobs:
    def test__single_job_id_not_split(
        self, asassn_client: AsasSnClient, deleted_urls: list
    ):
        # Act
        asassn_client.delete_jobs("J_abc")

        # Assert
        assert deleted_urls == [f"{AsasSnClient.asassn_forced_jobs_url}/J_abc"]

    def test__list_of_job_ids(self, asassn_client: AsasSnClient, deleted_urls: list):
        # Act
        asassn_client.delete_jobs(["J_a", "J_b"])

        # Assert
        assert len(deleted_urls) == 2
        assert deleted_urls[1].endswith("/J_b")
