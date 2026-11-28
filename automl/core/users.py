"""Accounts and bearer tokens.

Passwords are hashed with scrypt from the standard library. Tokens are random,
shown once, and stored only as sha256, so reading the database is not enough
to sign in. Accounts are made from the shell (`automl user add`), so nobody
can create one over the network.
"""

from __future__ import annotations

import hashlib
import hmac
import re
import secrets
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta

from sqlmodel import select

from automl.core.config import get_settings
from automl.core.db import ApiToken, Role, User, session, utcnow

USERNAME = re.compile(r"^[a-z][a-z0-9_.-]{1,31}$")
MIN_PASSWORD = 10
TOKEN_PREFIX = "aml_"
# scrypt cost: ~50 ms and 16 MiB per check on the head node.
N, R, P = 2**14, 8, 1


class UserError(ValueError):
    pass


@dataclass(frozen=True)
class Identity:
    """Who made a request. Plain data, safe to keep on request.state."""

    user_id: int
    username: str
    role: Role
    token_id: int

    @property
    def is_admin(self) -> bool:
        return self.role is Role.admin


def hash_password(password: str) -> str:
    salt = secrets.token_bytes(16)
    digest = hashlib.scrypt(password.encode(), salt=salt, n=N, r=R, p=P)
    return f"scrypt${N}${R}${P}${salt.hex()}${digest.hex()}"


def check_password(password: str, stored: str) -> bool:
    try:
        scheme, n, r, p, salt, digest = stored.split("$")
        if scheme != "scrypt":
            return False
        got = hashlib.scrypt(password.encode(), salt=bytes.fromhex(salt), n=int(n), r=int(r), p=int(p))
    except (ValueError, TypeError):
        return False
    return hmac.compare_digest(got.hex(), digest)


# A real hash to check against when the username is unknown, so a wrong
# username takes as long as a wrong password and names can't be probed.
_DUMMY = hash_password(secrets.token_hex(8))


def _token_hash(token: str) -> str:
    return hashlib.sha256(token.encode()).hexdigest()


def _aware(dt: datetime) -> datetime:
    # SQLite returns naive datetimes; everything here is stored as UTC.
    return dt if dt.tzinfo else dt.replace(tzinfo=UTC)


def _validate(username: str, password: str | None) -> None:
    if not USERNAME.match(username):
        raise UserError("username: 2-32 characters, lowercase letters, digits, '.', '_' or '-', starting with a letter")
    if password is not None and len(password) < MIN_PASSWORD:
        raise UserError(f"password must be at least {MIN_PASSWORD} characters")


def add_user(username: str, password: str, role: Role = Role.member) -> User:
    _validate(username, password)
    with session() as s:
        if s.exec(select(User).where(User.username == username)).first():
            raise UserError(f"user {username!r} already exists")
        user = User(username=username, password_hash=hash_password(password), role=role)
        s.add(user)
        s.commit()
        s.refresh(user)
        return user


def list_users() -> list[User]:
    with session() as s:
        return list(s.exec(select(User).order_by(User.username)).all())


def _get(s, username: str) -> User:
    user = s.exec(select(User).where(User.username == username)).first()
    if user is None:
        raise UserError(f"no user {username!r}")
    return user


def _revoke_all(s, user_id: int) -> int:
    tokens = s.exec(select(ApiToken).where(ApiToken.user_id == user_id)).all()
    for t in tokens:
        s.delete(t)
    return len(tokens)


def set_password(username: str, password: str) -> None:
    """New password; every existing sign-in for the user stops working."""
    _validate(username, password)
    with session() as s:
        user = _get(s, username)
        user.password_hash = hash_password(password)
        _revoke_all(s, user.id)
        s.add(user)
        s.commit()


def set_role(username: str, role: Role) -> None:
    with session() as s:
        user = _get(s, username)
        user.role = role
        s.add(user)
        s.commit()


def remove_user(username: str) -> None:
    with session() as s:
        user = _get(s, username)
        _revoke_all(s, user.id)
        s.delete(user)
        s.commit()


def sign_out_everywhere(username: str) -> int:
    with session() as s:
        n = _revoke_all(s, _get(s, username).id)
        s.commit()
        return n


def has_admin() -> bool:
    with session() as s:
        return s.exec(select(User).where(User.role == Role.admin, User.disabled == False)).first() is not None


def sign_in(username: str, password: str, label: str | None = None) -> tuple[str, ApiToken, User]:
    """Check a password and issue a new token. Returns the token once, in clear."""
    with session() as s:
        user = s.exec(select(User).where(User.username == username.strip().lower())).first()
        ok = check_password(password, user.password_hash if user else _DUMMY)
        if user is None or not ok or user.disabled:
            raise UserError("wrong username or password")
        token = TOKEN_PREFIX + secrets.token_urlsafe(32)
        row = ApiToken(
            user_id=user.id,
            token_sha256=_token_hash(token),
            label=(label or "")[:80] or None,
            expires_at=utcnow() + timedelta(days=get_settings().token_days),
        )
        s.add(row)
        s.commit()
        s.refresh(row)
        s.refresh(user)
        return token, row, user


def identify(token: str | None) -> Identity | None:
    """The account behind a token, or None if it is unknown, expired or disabled."""
    if not token or not token.startswith(TOKEN_PREFIX):
        return None
    with session() as s:
        row = s.exec(select(ApiToken).where(ApiToken.token_sha256 == _token_hash(token))).first()
        if row is None:
            return None
        if _aware(row.expires_at) <= utcnow():
            s.delete(row)
            s.commit()
            return None
        user = s.get(User, row.user_id)
        if user is None or user.disabled:
            return None
        return Identity(user_id=user.id, username=user.username, role=user.role, token_id=row.id)


def revoke(token_id: int) -> None:
    with session() as s:
        row = s.get(ApiToken, token_id)
        if row is not None:
            s.delete(row)
            s.commit()
