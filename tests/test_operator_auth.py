# SPDX-License-Identifier: Apache-2.0
"""Real TLS handshakes against one unchanged operator trust anchor."""
import datetime as dt
import socket
import ssl
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest

pytest.importorskip("nacl")
pytest.importorskip("aiohttp")
from cryptography import x509
from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric import ec

from mindseed import pack, slot_worker


@pytest.fixture
def operator(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "verda"))
    import client

    folder = tmp_path / "issuer"
    client.keypair(folder)
    ca = client.auth.issuer((folder / "issuer.crt").read_bytes())
    server, _ = slot_worker.identity(tmp_path)
    client.auth.require_operator(server, ca)

    def exchange(ctx):
        a, b = socket.socketpair()
        a.settimeout(5)
        b.settimeout(5)

        def accept():
            with server.wrap_socket(a, server_side=True) as conn:
                client.auth.check_peer(conn, ca)
                conn.sendall(b"ok")
                return conn.getpeercert(binary_form=True)

        with ThreadPoolExecutor(max_workers=1) as pool:
            pending = pool.submit(accept)
            try:
                with ctx.wrap_socket(b) as peer:
                    response = peer.recv(2)
            except OSError:
                pending.result()
                raise
            result = pending.result()
            assert response == b"ok"
            return x509.load_der_x509_certificate(result)

    return client, folder, exchange


def test_automatic_rotation(operator):
    client, folder, exchange = operator
    before = {p.name: p.read_bytes() for p in folder.iterdir()}
    assert set(before) == {"issuer.crt", "issuer.key"}
    first, ca, leaf = client.operator_context(folder)
    with pytest.raises(ValueError, match="wrong issuer"):
        client.operator_context(folder, "00" * 32)
    second, same_ca, other = client.operator_context(folder, ca.fingerprint(client.hashes.SHA256()).hex())
    assert exchange(first) == leaf
    assert exchange(second) == other
    assert same_ca == ca
    assert leaf.public_key() != other.public_key() and leaf.serial_number != other.serial_number
    assert leaf.not_valid_after_utc - leaf.not_valid_before_utc == dt.timedelta(minutes=65)
    assert {p.name: p.read_bytes() for p in folder.iterdir()} == before
    with pytest.raises(FileExistsError):
        client.keypair(folder)


def test_only_matching_issuer_can_connect(operator, tmp_path):
    client, folder, exchange = operator
    other = tmp_path / "other"
    client.keypair(other)
    with pytest.raises(ssl.SSLError):
        exchange(client.operator_context(other)[0])
    pack.atomic(folder / "issuer.key", (other / "issuer.key").read_bytes())
    with pytest.raises(ValueError, match="key mismatch"):
        client.operator_context(folder)


def test_no_leaf_or_second_anchor_in_build(operator):
    client, folder, _ = operator
    _, ca, leaf = client.operator_context(folder)
    with pytest.raises(ValueError, match="profile"):
        client.auth.issuer(leaf.public_bytes(client.auth.PEM))
    with pytest.raises(ValueError, match="exactly one"):
        client.auth.issuer(2 * ca.public_bytes(client.auth.PEM))


@pytest.mark.parametrize("minutes", [-1, 10, 120])
def test_reject_expired_too_short_or_too_long(operator, tmp_path, minutes):
    client, folder, exchange = operator
    ctx, ca, _ = client.operator_context(folder)
    key = ec.generate_private_key(ec.SECP256R1())
    signer = serialization.load_pem_private_key((folder / "issuer.key").read_bytes(), None)
    # A valid signature alone is insufficient: enforce slot and lifetime limits.
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(client.auth, "LIFETIME", dt.timedelta(minutes=minutes))
        leaf = client.certificate(key, signer, ca)
    path = tmp_path / "test.pem"
    pack.atomic(path, client.private_pem(key) + leaf.public_bytes(client.auth.PEM))
    ctx.load_cert_chain(path)
    if minutes < 0:
        with pytest.raises(ssl.SSLError):
            exchange(ctx)
    else:
        with pytest.raises(ValueError, match="lifetime"):
            exchange(ctx)
