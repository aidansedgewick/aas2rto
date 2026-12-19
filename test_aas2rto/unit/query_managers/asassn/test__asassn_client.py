import re

import pytest

import pandas as pd

from astropy.table import Table

from aas2rto.query_managers.asassn.asassn_client import (
    AsasSnClient,
    AsasSnClientWarning,
    AsasSnJobResult,
    AsasSnJobStatus,
    AsasSnSubmission,
)


# MockAsasSnServer is in test_aas2rto/unit/query_managers/asassn/conftest.py


@pytest.fixture
def asassn_client(asassn_api_token: str):
    return AsasSnClient(asassn_api_token)


@pytest.fixture
def job_parameters():
    return {"ra_deg": 159.912129, "dec_deg": 25.320422, "method": "subtraction"}


##===== Testing starts here =====##


class Test__InitClient:
    def test__init(self, asassn_api_token: str):
        # Act
        client = AsasSnClient(asassn_api_token)

        # Assert
        assert client.jobs_url == "https://asassn-v3.ifa.hawaii.edu/forced/jobs"
        assert client.status_url == "https://asassn-v3.ifa.hawaii.edu/forced/status"
        assert client.timeout == AsasSnClient.default_timeout

    def test__other_base_url(self):
        # Act
        client = AsasSnClient("token", base_url="https://other.mock/", timeout=5.0)

        # Assert
        assert client.jobs_url == "https://other.mock/forced/jobs"
        assert client.timeout == 5.0


class Test__Headers:
    def test__token_headers(self, asassn_client: AsasSnClient):
        # Act
        headers = asassn_client.build_token_headers()

        # Assert
        assert headers["Authorization"] == "Bearer api_token_1234"
        assert "X-Forced-Key" not in headers

    def test__job_headers(self, asassn_client: AsasSnClient):
        # Act
        headers = asassn_client.build_job_headers("access_abc")

        # Assert
        assert headers["X-Forced-Key"] == "access_abc"
        assert headers["Authorization"] == "Bearer api_token_1234"


class Test__IdempotencyKey:
    def test__allowed_format(self):
        # Act
        idempotency_key = AsasSnClient.new_idempotency_key()

        # Assert: 16-64 letters, digits and hyphens.
        assert re.fullmatch(r"[A-Za-z0-9-]{16,64}", idempotency_key)

    def test__unique(self):
        # Assert
        assert AsasSnClient.new_idempotency_key() != AsasSnClient.new_idempotency_key()


class Test__CheckJobParameters:
    def test__valid(self, job_parameters: dict):
        # Act
        AsasSnClient.check_job_parameters(job_parameters)  # No raise, no warn

    @pytest.mark.parametrize("missing_key", ["ra_deg", "dec_deg", "method"])
    def test__missing_required_raises(self, job_parameters: dict, missing_key: str):
        # Arrange
        job_parameters.pop(missing_key)

        # Act
        with pytest.raises(ValueError, match=missing_key):
            AsasSnClient.check_job_parameters(job_parameters)

    def test__unknown_method_raises(self, job_parameters: dict):
        # Arrange
        job_parameters["method"] = "psf"

        # Act
        with pytest.raises(ValueError):
            AsasSnClient.check_job_parameters(job_parameters)

    def test__last_days_and_jd_min_raises(self, job_parameters: dict):
        # Arrange
        job_parameters.update(last_days=30.0, jd_min=2461000.5)

        # Act
        with pytest.raises(ValueError):
            AsasSnClient.check_job_parameters(job_parameters)

    def test__unknown_key_warns(self, job_parameters: dict):
        # Arrange
        job_parameters["weird_key"] = 1.0

        # Act
        with pytest.warns(AsasSnClientWarning):
            AsasSnClient.check_job_parameters(job_parameters)


class Test__ReturnTypes:
    def test__bad_return_type_raises(self):
        # Act
        with pytest.raises(ValueError):
            AsasSnClient.check_return_type("bad_type")

    def test__empty_pandas(self):
        # Act
        lightcurve = AsasSnClient.get_empty_lightcurve(return_type="pandas")

        # Assert
        assert lightcurve.empty
        assert list(lightcurve.columns) == AsasSnClient.lightcurve_columns

    def test__empty_astropy(self):
        # Act
        lightcurve = AsasSnClient.get_empty_lightcurve(return_type="astropy")

        # Assert
        assert len(lightcurve) == 0
        assert lightcurve.colnames == AsasSnClient.lightcurve_columns

    def test__empty_records(self):
        # Assert
        assert AsasSnClient.get_empty_lightcurve(return_type="records") == []


class Test__ProcessJobData:
    def test__pandas(self, asassn_columns: list, asassn_rows: list):
        # Act
        lightcurve = AsasSnClient.process_job_data(asassn_columns, asassn_rows)

        # Assert
        assert isinstance(lightcurve, pd.DataFrame)
        assert len(lightcurve) == 3
        assert lightcurve["JD"].iloc[0] == pytest.approx(2461364.89565)
        assert lightcurve["IMAGE"].iloc[0] == "conv_bq879976"

    def test__astropy(self, asassn_columns: list, asassn_rows: list):
        # Act
        lightcurve = AsasSnClient.process_job_data(
            asassn_columns, asassn_rows, return_type="astropy"
        )

        # Assert
        assert isinstance(lightcurve, Table)
        assert len(lightcurve) == 3
        assert "flux(mJy)" in lightcurve.colnames

    def test__records(self, asassn_columns: list, asassn_rows: list):
        # Act
        lightcurve = AsasSnClient.process_job_data(
            asassn_columns, asassn_rows, return_type="records"
        )

        # Assert
        assert lightcurve[0]["qual"] == 0
        assert lightcurve[2]["qual"] == 1024

    def test__no_rows_keeps_columns(self, asassn_columns: list):
        # Act
        lightcurve = AsasSnClient.process_job_data(asassn_columns, [])

        # Assert
        assert lightcurve.empty
        assert list(lightcurve.columns) == asassn_columns


class Test__Status:
    def test__get_status(self, asassn_client: AsasSnClient):
        # Act
        status = asassn_client.get_forced_photom_status()

        # Assert
        assert status["caller"]["images_left_today"] == 99000


class Test__SubmitJob:
    def test__submit(
        self, asassn_client: AsasSnClient, job_parameters: dict, mock_asassn_server
    ):
        # Act
        submission = asassn_client.submit_forced_photom_job(job_parameters)

        # Assert
        assert isinstance(submission, AsasSnSubmission)
        assert submission.http_code == AsasSnClient.HTTP_JOB_SUBMITTED
        assert submission.is_submitted
        assert submission.job_id == "J_done00"
        assert submission.access_key == "access_J_done00"
        sent_payload = mock_asassn_server.submitted_payloads[0]
        assert sent_payload["idempotency_key"] == submission.idempotency_key
        assert sent_payload["method"] == "subtraction"

    def test__does_not_modify_parameters(
        self, asassn_client: AsasSnClient, job_parameters: dict
    ):
        # Act
        asassn_client.submit_forced_photom_job(job_parameters)

        # Assert
        assert "idempotency_key" not in job_parameters

    def test__same_key_same_job(
        self, asassn_client: AsasSnClient, job_parameters: dict, mock_asassn_server
    ):
        # Arrange
        first = asassn_client.submit_forced_photom_job(job_parameters)
        mock_asassn_server.next_job_id = "J_other00"

        # Act
        repeat = asassn_client.submit_forced_photom_job(
            job_parameters, idempotency_key=first.idempotency_key
        )

        # Assert
        assert repeat.http_code == AsasSnClient.HTTP_JOB_EXISTS
        assert repeat.job_id == first.job_id

    def test__throttled(
        self, asassn_client: AsasSnClient, job_parameters: dict, mock_asassn_server
    ):
        # Arrange
        mock_asassn_server.submit_status_code = 429

        # Act
        submission = asassn_client.submit_forced_photom_job(job_parameters)

        # Assert
        assert submission.is_throttled
        assert not submission.is_submitted
        assert submission.error == "too_many_jobs"
        assert submission.retry_after == 60.0

    def test__bad_request(
        self, asassn_client: AsasSnClient, job_parameters: dict, mock_asassn_server
    ):
        # Arrange
        mock_asassn_server.submit_status_code = 400

        # Act
        submission = asassn_client.submit_forced_photom_job(job_parameters)

        # Assert
        assert not submission.is_submitted
        assert not submission.is_throttled
        assert submission.error == "invalid_field"

    def test__bad_parameters_not_sent(
        self, asassn_client: AsasSnClient, job_parameters: dict, mock_asassn_server
    ):
        # Arrange
        job_parameters.pop("method")

        # Act
        with pytest.raises(ValueError):
            asassn_client.submit_forced_photom_job(job_parameters)

        # Assert
        assert mock_asassn_server.submitted_payloads == []


class Test__RecoverJobData:
    def recover(self, asassn_client: AsasSnClient, job_id: str, **kwargs):
        access_key = f"access_{job_id}"
        return asassn_client.recover_job_data(job_id, access_key, **kwargs)

    def test__running(self, asassn_client: AsasSnClient):
        # Act
        result = self.recover(asassn_client, "J_running00")

        # Assert
        assert isinstance(result, AsasSnJobResult)
        assert result.job_status is AsasSnJobStatus.SUBMITTED_NOT_FINISHED
        assert result.job_state == "running"
        assert result.lightcurve is None
        assert (result.images_done, result.images_total) == (10, 69)

    def test__done_pandas(self, asassn_client: AsasSnClient):
        # Act
        result = self.recover(asassn_client, "J_done00")

        # Assert
        assert result.job_status is AsasSnJobStatus.RETURNED_WITH_DATA
        assert result.job_state == "done"
        assert isinstance(result.lightcurve, pd.DataFrame)
        assert len(result.lightcurve) == 3
        assert result.images_charged == 519

    def test__done_astropy(self, asassn_client: AsasSnClient):
        # Act
        result = self.recover(asassn_client, "J_done00", return_type="astropy")

        # Assert
        assert isinstance(result.lightcurve, Table)
        assert len(result.lightcurve) == 3

    def test__partial_has_data(self, asassn_client: AsasSnClient):
        # Act
        result = self.recover(asassn_client, "J_partial00")

        # Assert
        assert result.job_status is AsasSnJobStatus.RETURNED_WITH_DATA
        assert result.job_state == "partial"
        assert result.message == "Some cameras down."

    def test__no_data(self, asassn_client: AsasSnClient, asassn_columns: list):
        # Act
        result = self.recover(asassn_client, "J_no_data00")

        # Assert
        assert result.job_status is AsasSnJobStatus.RETURNED_WITHOUT_DATA
        assert result.lightcurve.empty
        assert list(result.lightcurve.columns) == asassn_columns

    @pytest.mark.parametrize("job_id", ["J_failed00", "J_cancelled00"])
    def test__failed_or_cancelled(self, asassn_client: AsasSnClient, job_id: str):
        # Act
        result = self.recover(asassn_client, job_id)

        # Assert
        assert result.job_status is AsasSnJobStatus.RETURNED_WITH_ERROR
        assert result.lightcurve.empty
        assert result.lightcurve is not None

    def test__failed_message(self, asassn_client: AsasSnClient):
        # Act
        result = self.recover(asassn_client, "J_failed00")

        # Assert
        assert result.message == "Source too bright."

    @pytest.mark.parametrize(
        "job_id", ["J_expired00", "J_state_expired00", "J_result_expired00"]
    )
    def test__expired(self, asassn_client: AsasSnClient, job_id: str):
        # Act
        result = self.recover(asassn_client, job_id)

        # Assert
        assert result.job_status is AsasSnJobStatus.EXPIRED
        assert result.job_status.should_resubmit
        assert result.lightcurve is None

    def test__http_error_not_json(self, asassn_client: AsasSnClient):
        # Act
        result = self.recover(asassn_client, "J_throttle00")

        # Assert
        assert result.job_status is AsasSnJobStatus.RETURNED_WITH_ERROR
        assert result.http_code == AsasSnClient.HTTP_THROTTLED
        assert result.message == "Too Many Requests"

    def test__wrong_access_key(self, asassn_client: AsasSnClient):
        # Act
        result = asassn_client.recover_job_data("J_done00", "access_wrong")

        # Assert
        assert result.job_status is AsasSnJobStatus.RETURNED_WITH_ERROR
        assert result.http_code == 403
        assert result.error == "forbidden"

    def test__method_all_uses_product(self, asassn_client: AsasSnClient):
        # Act
        subtracted = self.recover(asassn_client, "J_all00")
        reduced = self.recover(asassn_client, "J_all00", product="reduced")

        # Assert
        assert len(subtracted.lightcurve.columns) == 21
        assert list(reduced.lightcurve.columns) == ["JD", "BJD", "UT_date"]

    def test__bad_return_type_raises(self, asassn_client: AsasSnClient):
        # Act
        with pytest.raises(ValueError):
            self.recover(asassn_client, "J_done00", return_type="blah")


class Test__CancelJob:
    def test__cancel(self, asassn_client: AsasSnClient, mock_asassn_server):
        # Act
        response = asassn_client.cancel_job("J_running00", "access_J_running00")

        # Assert
        assert response.status_code == 200
        assert mock_asassn_server.cancelled_urls == [
            "https://asassn-v3.ifa.hawaii.edu/forced/jobs/J_running00"
        ]
