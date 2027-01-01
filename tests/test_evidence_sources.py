# SPDX-License-Identifier: Apache-2.0
import hashlib
import io
import json
import sys
from pathlib import Path
from unittest.mock import Mock

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import evidence_lookup as reader
import exa_search

from mindseed import local, pack


@pytest.fixture
def http(monkeypatch):
    monkeypatch.setenv("EXA_API_KEY", "test-secret")
    connection = Mock()
    monkeypatch.setattr(exa_search.http.client, "HTTPSConnection", connection)
    response = connection.return_value.getresponse.return_value
    response.status = 200
    return connection, response


def test_local_lookup_and_misses_stay_local(http, monkeypatch, tmp_path, capsys):
    connection, _ = http
    monkeypatch.setenv("HOME", str(tmp_path))
    folder = tmp_path / "drive"
    base = tmp_path / "text"
    base.mkdir()
    (base / "guide.txt").write_text("The R7 interval is 15 seconds.")
    manifest = pack.pack(base, folder, "manual", "Apache-2.0")
    for device, expected in (("R7", "candidate"), ("R9", "no_unique_match")):
        monkeypatch.setattr(sys, "stdin", io.StringIO(f"What is the {device} interval?\n"))
        reader.main([str(folder), "--expect-root", manifest["root"], "--cache-index"])
        result = json.loads(capsys.readouterr().out)
        assert result["status"] == expected and result["root"] == manifest["root"]
        assert "leads" not in result
    assert len(list(local.cache_dir().glob("*.sqlite"))) == 1
    connection.assert_not_called()


def test_web_citations_are_highlight_relative_and_query_only(http, monkeypatch, capsys):
    connection, response = http
    question = "What is the R7 interval?"
    monkeypatch.setattr(sys, "stdin", io.StringIO(question + "\nprivate notes\n"))
    text = "Caf\u00e9\r\nOther field. The R7 interval is 15 seconds."
    url = "https://manual.example/guide"
    response.read.return_value = json.dumps(
        {
            "results": [
                {"url": "file:///notes", "highlights": ["The R7 interval is secret."]},
                {"url": url, "highlights": ["First excerpt.", text]},
            ]
        }
    ).encode()
    reader.main(["--exa"])
    connection.assert_called_once_with("api.exa.ai", timeout=15)
    conn = connection.return_value
    conn.request.assert_called_once()
    method, path, body, headers = conn.request.call_args.args
    assert (method, path) == ("POST", "/search")
    assert json.loads(body) == {
        "query": question,
        "type": "auto",
        "numResults": 5,
        "contents": {"highlights": True},
    }
    assert headers["x-api-key"] == "test-secret"
    conn.close.assert_called_once()
    output = capsys.readouterr().out
    assert "test-secret" not in output
    result = json.loads(output)
    cite = result["citation"]
    assert "root" not in result and "file" not in cite
    assert cite["url"] == url and cite["highlight"] == 1
    assert cite["highlight_sha256"] == hashlib.sha256(text.encode()).hexdigest()
    assert text.encode()[cite["start"] : cite["end"]].decode() == result["quote"]
    assert result["quote"] == "The R7 interval is 15 seconds."


def test_web_abstention_keeps_leads_separate(http, monkeypatch, capsys):
    _, response = http
    monkeypatch.setattr(sys, "stdin", io.StringIO("When is the event?"))
    monkeypatch.setattr(reader, "generator", lambda *_: lambda prompt: "0")
    response.read.return_value = json.dumps(
        {
            "results": [
                {
                    "url": "https://example.org",
                    "highlights": ["The event is popular.", "No dates.", "Map."],
                }
            ]
        }
    ).encode()
    reader.main(["--exa", "--method", "evidence", "--model", "test", "--llama-dir", "."])
    result = json.loads(capsys.readouterr().out)
    assert result["status"] == "no_confident_quote"
    assert "quote" not in result and len(result["leads"]) == 3


@pytest.mark.parametrize("flags", [["private"], ["--expect-root", "abc"], ["--cache-index"]])
def test_web_never_mixes_local_and_remote(http, flags):
    connection, _ = http
    with pytest.raises(SystemExit):
        reader.main(["--exa", *flags])
    connection.assert_not_called()


def test_no_key_no_request(http, monkeypatch):
    connection, _ = http
    monkeypatch.delenv("EXA_API_KEY")
    with pytest.raises(ValueError, match="EXA_API_KEY"):
        exa_search.search("example")
    connection.assert_not_called()


@pytest.mark.parametrize(
    "status,body",
    [
        (302, b""),
        (401, b"test-secret"),
        (200, b"not json"),
        (200, b"{}"),
        (200, b"x" * (exa_search.MAX_RESPONSE + 1)),
    ],
    ids=["redirect", "auth", "malformed", "shape", "oversize"],
)
def test_no_retry_or_error_body(http, status, body):
    connection, response = http
    response.status = status
    response.read.return_value = body
    with pytest.raises(RuntimeError) as error:
        exa_search.search("private question")
    assert "test-secret" not in str(error.value) and "private" not in str(error.value)
    connection.return_value.request.assert_called_once()
    connection.return_value.close.assert_called_once()
