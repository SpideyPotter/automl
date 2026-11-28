"""Sign-in: accounts, tokens, the admin role, and the routes that need them."""
# ruff: noqa: F811 -- imported pytest fixture

import io
import sys
from datetime import timedelta

import pytest
from fastapi.testclient import TestClient
from sqlmodel import select

from automl import cli
from automl.api import auth
from automl.api.app import app
from automl.core import users
from automl.core.db import AdapterStatus, ApiToken, CodedAdapter, Role, session, utcnow
from tests.test_scheduler import db, seed  # noqa: F401

PASSWORD = "correct horse battery"


@pytest.fixture
def signin_on(db, monkeypatch):
    from automl.core import config

    monkeypatch.setenv("AUTOML_AUTH", "true")
    config.get_settings.cache_clear()
    users.add_user("ada", PASSWORD, Role.admin)
    users.add_user("bob", PASSWORD, Role.member)
    # No `with`: lifespan (and so the scheduler) never starts in these tests.
    return TestClient(app)


def token_for(client, name):
    r = client.post("/auth/token", json={"username": name, "password": PASSWORD, "label": "Pixel 8"})
    assert r.status_code == 200, r.text
    return {"Authorization": f"Bearer {r.json()['token']}"}


# ---- accounts ------------------------------------------------------------------
def test_password_hash_round_trip():
    stored = users.hash_password(PASSWORD)
    assert stored.startswith("scrypt$") and PASSWORD not in stored
    assert users.check_password(PASSWORD, stored)
    assert not users.check_password(PASSWORD + "x", stored)
    assert not users.check_password(PASSWORD, "garbage")


@pytest.mark.parametrize(
    "name,password,why",
    [("Ada", PASSWORD, "username"), ("a", PASSWORD, "username"), ("ada", "short", "at least 10")],
)
def test_account_rules(db, name, password, why):
    with pytest.raises(users.UserError, match=why):
        users.add_user(name, password)


def test_duplicate_and_tokens_are_stored_hashed(db):
    users.add_user("ada", PASSWORD, Role.admin)
    with pytest.raises(users.UserError, match="already exists"):
        users.add_user("ada", PASSWORD)
    token, _row, user = users.sign_in("ada", PASSWORD)
    assert token.startswith(users.TOKEN_PREFIX) and user.role is Role.admin
    with session() as s:
        assert token not in {t.token_sha256 for t in s.exec(select(ApiToken)).all()}
    assert users.identify(token).username == "ada"
    with pytest.raises(users.UserError, match="wrong username or password"):
        users.sign_in("ada", "nope nope nope")
    with pytest.raises(users.UserError, match="wrong username or password"):
        users.sign_in("nobody", PASSWORD)


def test_expired_and_revoked_tokens_stop_working(db):
    users.add_user("ada", PASSWORD)
    token, row, _ = users.sign_in("ada", PASSWORD)
    with session() as s:
        stored = s.get(ApiToken, row.id)
        stored.expires_at = utcnow() - timedelta(seconds=1)
        s.add(stored)
        s.commit()
    assert users.identify(token) is None
    token, _, _ = users.sign_in("ada", PASSWORD)
    users.set_password("ada", PASSWORD + "!")
    assert users.identify(token) is None
    assert users.identify("aml_made_up") is None and users.identify(None) is None


# ---- sign-in off: unchanged behaviour -------------------------------------------
def test_off_by_default_everything_is_open(db):
    client = TestClient(app)
    assert client.get("/studies").status_code == 200
    assert client.get("/auth/me").json() == {"auth": False, "username": None, "role": "admin"}
    assert client.post("/auth/token", json={"username": "a", "password": "b"}).status_code == 404


# ---- sign-in on -----------------------------------------------------------------
def test_routes_need_a_token(signin_on):
    client = signin_on
    r = client.get("/studies")
    assert r.status_code == 401 and r.headers["www-authenticate"] == "Bearer"
    assert r.json() == {"detail": "sign in first"}
    assert client.get("/studies", headers={"Authorization": "Bearer aml_wrong"}).json()["detail"].startswith(
        "your sign-in expired"
    )
    assert client.get("/healthz").status_code != 401
    page = client.get("/", headers={"accept": "text/html"}, follow_redirects=False)
    assert page.status_code == 303 and page.headers["location"] == "/login?next=/"
    assert client.get("/login").status_code == 200


def test_bearer_token_flow(signin_on):
    client = signin_on
    assert client.post("/auth/token", json={"username": "ada", "password": "x"}).status_code == 401
    headers = token_for(client, "ada")
    assert client.get("/studies", headers=headers).status_code == 200
    assert client.get("/auth/me", headers=headers).json() == {"auth": True, "username": "ada", "role": "admin"}
    assert client.post("/auth/logout", headers=headers).json() == {"signed_out": True}
    assert client.get("/studies", headers=headers).status_code == 401


def test_only_admins_decide_about_generated_code(signin_on):
    client = signin_on
    member, admin = token_for(client, "bob"), token_for(client, "ada")
    for path in ("/adapters/999/approve", "/adapters/999/reject", "/ui/adapters/999/approve", "/admin/setup"):
        r = client.post(path, headers=member, follow_redirects=False)
        assert r.status_code == 403 and r.json()["detail"] == "only an admin can do this", path
    # Past the role check, an admin reaches the route itself.
    assert client.post("/adapters/999/approve", headers=admin).status_code == 404


def test_web_login_sets_a_strict_cookie(signin_on):
    client = signin_on
    bad = client.post("/ui/login", data={"username": "ada", "password": "x", "next": "/studies/new"},
                      follow_redirects=False)
    assert bad.status_code == 303 and "error=" in bad.headers["location"]
    r = client.post("/ui/login", data={"username": "ada", "password": PASSWORD, "next": "//evil.example"},
                    follow_redirects=False)
    assert r.status_code == 303 and r.headers["location"] == "/"
    cookie = r.headers["set-cookie"].lower()
    assert "httponly" in cookie and "samesite=strict" in cookie
    assert client.get("/studies").status_code == 200  # the client kept the cookie
    out = client.post("/ui/logout", follow_redirects=False)
    assert out.headers["location"] == "/login"
    client.cookies.clear()
    assert client.get("/studies").status_code == 401


@pytest.mark.parametrize("raw,safe", [("/runs/3/view", "/runs/3/view"), ("//x.example", "/"),
                                       ("https://x.example", "/"), ("/\\x.example", "/"), (None, "/")])
def test_safe_next(raw, safe):
    assert auth.safe_next(raw) == safe


# ---- adapters list ----------------------------------------------------------------
def test_study_adapters_list(db):
    study = seed(models=())
    with session() as s:
        s.add(CodedAdapter(model="m_one", description="first", study_id=study))
        s.add(CodedAdapter(model="m_two", description="second", study_id=study,
                           status=AdapterStatus.awaiting_approval))
        s.commit()
    client = TestClient(app)
    rows = client.get(f"/studies/{study}/adapters").json()
    assert [r["model"] for r in rows] == ["m_two", "m_one"]
    assert rows[0]["status"] == "awaiting_approval" and "code" not in rows[0]
    assert client.get("/studies/999/adapters").status_code == 404


# ---- the command ---------------------------------------------------------------
def test_user_commands(db, monkeypatch, capsys):
    monkeypatch.chdir(db)
    monkeypatch.setattr(sys, "stdin", io.StringIO(PASSWORD + "\n"))
    assert cli.main(["user", "add", "ada", "--role", "admin"]) == 0
    assert cli.main(["user", "role", "ada", "member"]) == 0
    assert cli.main(["user", "list"]) == 0
    assert "ada" in capsys.readouterr().out and not users.has_admin()
    assert cli.main(["user", "remove", "ada"]) == 0
    assert cli.main(["user", "remove", "ada"]) == 1


def test_start_refuses_a_public_bind_without_sign_in(db, monkeypatch, capsys):
    monkeypatch.chdir(db)
    monkeypatch.delenv("AUTOML_AUTH", raising=False)
    port = 1 + max(1024, 40000)
    assert cli.main(["start", "local", "--host", "0.0.0.0", "--port", str(port)]) == 1
    assert "refusing to listen" in capsys.readouterr().err
