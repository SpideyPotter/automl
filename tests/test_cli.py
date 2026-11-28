"""The `automl` command, without starting a real server."""

import socket

import pytest

from automl import cli


def free_port() -> int:
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


def test_parser_knows_every_command():
    for argv in (["start", "dgx", "-f"], ["stop"], ["status"], ["logs", "-n", "5"],
                 ["setup", "--force"], ["url"], ["version"]):
        assert callable(cli.parser().parse_args(argv).fn)


def test_status_and_stop_when_nothing_runs(capsys):
    port = str(free_port())
    assert cli.main(["status", "--port", port]) == 3
    assert cli.main(["stop", "--port", port]) == 0
    assert "not running" in capsys.readouterr().out


def test_start_rejects_unknown_profile(capsys):
    assert cli.main(["start", "no-such-profile", "--port", str(free_port())]) == 1
    assert "no such profile" in capsys.readouterr().err


def test_start_refuses_a_port_held_by_something_else(capsys):
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        sock.listen()
        port = sock.getsockname()[1]
        assert cli.main(["start", "local", "--port", str(port)]) == 1
    assert "not AutoMl" in capsys.readouterr().err


@pytest.mark.parametrize("profile,trainer", [("local", "stub"), ("dgx", None)])
def test_server_env(monkeypatch, profile, trainer):
    monkeypatch.delenv("AUTOML_TRAINER", raising=False)
    env = cli.server_env(profile)
    assert env["AUTOML_PROFILE_NAME"] == profile
    assert env.get("AUTOML_TRAINER") == trainer
