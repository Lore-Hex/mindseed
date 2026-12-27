# SPDX-License-Identifier: Apache-2.0
import time
import uuid
from datetime import UTC, datetime

import pytest

pytest.importorskip("fcntl")
from mindseed.leases import Broker, quote


def offer():
    return {"resourceName": "h100-xlarge", "model": "H100", "gpuCount": 8, "pricePerHour": 63,
            "available": 1, "gpuAttestation": True, "enclave": "intel-tdx"}


class Provider:
    def __init__(self):
        self.tier = offer()
        self.calls = []
        self.response = {
            "success": True, "workloadUid": "wrk-abc", "resourceName": "h100-xlarge",
            "hourlyPrice": 63, "hardStopRequested": True, "attestation": {"verified": True},
            "hardStopAt": datetime.fromtimestamp(time.time() + 3600, UTC).isoformat(),
        }

    def call(self, method, path, payload=None, request_id=None):
        self.calls.append((method, path))
        if method == "POST":
            assert payload["hardstop_hours"] == 1 and payload["provider"] == "confidential"
            assert payload["ssh_key_uids"] == ["ssh-123"] and request_id
            if self.response is None:
                raise TimeoutError
            return self.response
        if method == "DELETE":
            assert path == "/api/volt/pods/wrk-abc"
            return {"success": True}
        if path == "/api/volt/pods":
            return [{"id": "wrk-abc", "resource_name": "h100-xlarge", "hourly_price": 63,
                     "hardstop_at": self.response["hardStopAt"], "provider": "confidential",
                     "confidential_compute": True, "ssh_ready": True}]
        return {"confidentialVm": {"tiers": [self.tier]}}


@pytest.fixture
def case(tmp_path):
    api = Provider()
    rid = str(uuid.uuid4())
    broker = Broker(tmp_path, api, arm=rid, max_cents=6300, ssh_id="ssh-123")
    return broker, api, {"action": "rent", "id": rid}


def test_disabled_by_default(tmp_path):
    api = Provider()
    with pytest.raises(ValueError, match="not armed"):
        Broker(tmp_path, api).dispatch({"action": "rent", "id": str(uuid.uuid4())})
    assert not api.calls
    with pytest.raises(ValueError):
        quote({"confidentialVm": {"tiers": [{**offer(), "enclave": "other"}]}})


@pytest.mark.parametrize("change", [{"gpuCount": 1}, {"gpuAttestation": False},
                                    {"available": 0}, {"pricePerHour": 64}])
def test_no_fallback_or_overpriced_rent(case, change):
    broker, api, cmd = case
    api.tier.update(change)
    with pytest.raises(ValueError):
        broker.dispatch(cmd)
    assert [method for method, _ in api.calls] == ["GET"]


def test_dedup_release_never_permits_private_data(case):
    broker, api, cmd = case
    result = broker.dispatch(cmd)
    assert result["phase"] == "rented_unverified"
    assert not result["private_data_allowed"]
    assert broker.dispatch(cmd) == result
    status = broker.dispatch({**cmd, "action": "status"})
    assert status["ssh_ready"] and not status["private_data_allowed"]
    assert broker.dispatch({**cmd, "action": "release"})["phase"] == "released"
    assert broker.dispatch(cmd)["phase"] == "released"
    assert [method for method, _ in api.calls] == ["GET", "POST", "GET", "DELETE"]


def test_unknown_charge_not_retried_after_restart(case):
    broker, api, cmd = case
    api.response = None
    with pytest.raises(TimeoutError):
        broker.dispatch(cmd)
    restart = Broker(broker.folder, api, arm=cmd["id"], max_cents=6300, ssh_id="ssh-123")
    assert restart.dispatch(cmd)["phase"] == "unknown_check_provider"
    assert [method for method, _ in api.calls] == ["GET", "POST"]


@pytest.mark.parametrize("change", [{"hardStopAt": None}, {"hourlyPrice": 99},
                                    {"resourceName": "h100-small"}, {"hardStopRequested": False}])
def test_release_on_contract_drift(case, change):
    broker, api, cmd = case
    api.response.update(change)
    assert broker.dispatch(cmd)["phase"] == "released"
    assert api.calls[-1][0] == "DELETE"
