# SPDX-License-Identifier: Apache-2.0
"""Trust one operator issuer for a measured image, never the system CA set."""
import datetime as dt
import ssl

from cryptography import x509
from cryptography.exceptions import InvalidSignature
from cryptography.hazmat.primitives import serialization

SKEW = dt.timedelta(minutes=5)
LIFETIME = dt.timedelta(hours=1)
SLOT = dt.timedelta(minutes=20)
CLIENT_ONLY = x509.ExtendedKeyUsage([x509.ExtendedKeyUsageOID.CLIENT_AUTH])
PEM = serialization.Encoding.PEM


def _profile(cert, *, ca):
    try:
        constraints = cert.extensions.get_extension_for_class(x509.BasicConstraints)
        usage = cert.extensions.get_extension_for_class(x509.KeyUsage)
        purpose = cert.extensions.get_extension_for_class(x509.ExtendedKeyUsage)
    except x509.ExtensionNotFound as exc:
        raise ValueError("incomplete operator certificate") from exc
    if (not constraints.critical or not usage.critical
            or constraints.value != x509.BasicConstraints(ca, 0 if ca else None)
            or usage.value.key_cert_sign != ca or usage.value.digital_signature == ca
            or purpose.value != CLIENT_ONLY):
        raise ValueError("wrong operator certificate profile")


def issuer(data):
    cert = x509.load_pem_x509_certificate(data)
    if cert.public_bytes(PEM) != data:
        raise ValueError("expected exactly one canonical operator issuer")
    _profile(cert, ca=True)
    try:
        cert.verify_directly_issued_by(cert)
    except InvalidSignature as exc:
        raise ValueError("invalid operator issuer signature") from exc
    now = dt.datetime.now(dt.UTC)
    if not cert.not_valid_before_utc <= now < cert.not_valid_after_utc - SLOT:
        raise ValueError("operator issuer will not cover a full slot")
    return cert


def require_operator(ctx, ca):
    ctx.load_verify_locations(cadata=ca.public_bytes(PEM).decode("ascii"))
    ctx.verify_flags |= ssl.VERIFY_X509_STRICT
    ctx.verify_mode = ssl.CERT_REQUIRED
    ctx.num_tickets = 0


def check_peer(conn, ca):
    # OpenSSL verified the TLS chain and proof of possession. Enforce the
    # additional Mindseed constraints before any evidence or GPU work.
    cert = x509.load_der_x509_certificate(conn.getpeercert(binary_form=True))
    _profile(cert, ca=False)
    try:
        cert.verify_directly_issued_by(ca)
    except InvalidSignature as exc:
        raise ValueError("wrong operator issuer") from exc
    start, end = cert.not_valid_before_utc, cert.not_valid_after_utc
    if (end - start > LIFETIME + SKEW or end > ca.not_valid_after_utc
            or not start <= dt.datetime.now(dt.UTC) < end - SLOT):
        raise ValueError("invalid operator credential lifetime")
