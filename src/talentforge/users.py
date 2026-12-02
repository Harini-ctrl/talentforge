"""Manage the people who can sign in to the UI, without opening .env by hand.

    python -m talentforge.users list
    python -m talentforge.users set asha recruiter              # asks for the password twice
    python -m talentforge.users set ravi viewer --generate      # makes one and prints it once
    python -m talentforge.users remove ravi
    python -m talentforge.users secret                          # adds SESSION_SECRET if missing

Passwords are stored in .env only as salted scrypt hashes (API_USERS). `set` also adds a
SESSION_SECRET if there is none. Restart the API afterwards; changing a password or role signs that
person out everywhere.
"""

from __future__ import annotations

import argparse
import getpass
import json
import re
import secrets
import sys
from pathlib import Path
from typing import Any

from talentforge.config import REPO_ROOT
from talentforge.security import MIN_PASSWORD_LENGTH, hash_password

ROLES = ("viewer", "recruiter", "admin")
NAME = re.compile(r"^[a-z0-9._-]{2,40}$")
# no look-alike characters (0/O, 1/l/I), so a generated password can be read out or typed
ALPHABET = "abcdefghijkmnpqrstuvwxyzABCDEFGHJKLMNPQRSTUVWXYZ23456789"
GENERATED_LENGTH = 16


def _read(env: Path) -> tuple[list[str], str]:
    raw = env.read_bytes().decode("utf-8") if env.exists() else ""
    newline = "\r\n" if "\r\n" in raw else "\n"
    return raw.splitlines(), newline


def _write(env: Path, lines: list[str], newline: str) -> None:
    tmp = env.with_name(env.name + ".tmp")
    tmp.write_bytes((newline.join(lines) + newline).encode("utf-8"))
    tmp.replace(env)


def _find(lines: list[str], key: str) -> int | None:
    return next((i for i, line in enumerate(lines) if line.startswith(f"{key}=")), None)


def _users(lines: list[str]) -> list[dict[str, Any]]:
    i = _find(lines, "API_USERS")
    if i is None:
        return []
    value = lines[i].split("=", 1)[1].strip().strip("'")
    users = json.loads(value) if value else []
    if not isinstance(users, list):
        raise SystemExit("API_USERS in .env is not a JSON list; fix it by hand first.")
    return users


def _save_users(lines: list[str], users: list[dict[str, Any]]) -> None:
    line = "API_USERS=" + json.dumps(users, separators=(",", ":"))
    i = _find(lines, "API_USERS")
    if i is None:
        lines.append(line)
    else:
        lines[i] = line


def _ensure_secret(lines: list[str]) -> bool:
    """Add SESSION_SECRET if it is missing or empty; True if it was added."""
    i = _find(lines, "SESSION_SECRET")
    if i is not None and lines[i].split("=", 1)[1].strip():
        return False
    line = "SESSION_SECRET=" + secrets.token_urlsafe(32)
    if i is None:
        lines.append(line)
    else:
        lines[i] = line
    return True


def _ask_password() -> str:
    first = getpass.getpass("Password: ")
    if len(first) < MIN_PASSWORD_LENGTH:
        raise SystemExit(f"Too short: use at least {MIN_PASSWORD_LENGTH} characters.")
    if getpass.getpass("Same password again: ") != first:
        raise SystemExit("The two passwords differ; nothing changed.")
    return first


def cmd_list(env: Path) -> None:
    users = _users(_read(env)[0])
    if not users:
        print("No users yet. Add one with: python -m talentforge.users set <name> <role>")
    for u in users:
        how = [w for w, key in (("password", "password_hash"), ("token", "token")) if u.get(key)]
        print(f"{u.get('name', '?'):<20} {u.get('role', 'recruiter'):<10} "
              f"signs in with: {' and '.join(how) or 'nothing'}")


def cmd_set(env: Path, name: str, role: str, generate: bool) -> None:
    name = name.strip().lower()
    if not NAME.match(name):
        raise SystemExit("Names are 2-40 characters: lowercase letters, digits, '.', '_' or '-'.")
    password = ("".join(secrets.choice(ALPHABET) for _ in range(GENERATED_LENGTH))
                if generate else _ask_password())
    lines, newline = _read(env)
    users = _users(lines)
    user = next((u for u in users if str(u.get("name", "")).lower() == name), None)
    if user is None:
        user = {"name": name}
        users.append(user)
    user["role"] = role
    user["password_hash"] = hash_password(password)
    _save_users(lines, users)
    added_secret = _ensure_secret(lines)
    _write(env, lines, newline)
    print(f"Saved {name} ({role}).")
    if generate:
        print(f"Password for {name}: {password}   (shown only now; keep it somewhere safe)")
    if added_secret:
        print("Added SESSION_SECRET, so sign-ins survive a restart.")
    print("Restart the API to apply.")


def cmd_remove(env: Path, name: str) -> None:
    lines, newline = _read(env)
    users = _users(lines)
    kept = [u for u in users if str(u.get("name", "")).lower() != name.strip().lower()]
    if len(kept) == len(users):
        raise SystemExit(f"No user called {name}.")
    _save_users(lines, kept)
    _write(env, lines, newline)
    print(f"Removed {name}. Restart the API to apply.")


def cmd_secret(env: Path) -> None:
    lines, newline = _read(env)
    if _ensure_secret(lines):
        _write(env, lines, newline)
        print("Added SESSION_SECRET. Restart the API to apply.")
    else:
        print("SESSION_SECRET is already set.")


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="python -m talentforge.users", description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--env-file", type=Path, default=REPO_ROOT / ".env",
                        help="the .env file to change (default: the repository's .env)")
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("list", help="show who can sign in (no secrets)")
    p_set = sub.add_parser("set", help="add a person or change their password or role")
    p_set.add_argument("name")
    p_set.add_argument("role", choices=ROLES)
    p_set.add_argument("--generate", action="store_true", help="make a strong password for them")
    p_remove = sub.add_parser("remove", help="stop a person from signing in")
    p_remove.add_argument("name")
    sub.add_parser("secret", help="add SESSION_SECRET if it is missing")
    args = parser.parse_args(argv)
    if args.command == "list":
        cmd_list(args.env_file)
    elif args.command == "set":
        cmd_set(args.env_file, args.name, args.role, args.generate)
    elif args.command == "remove":
        cmd_remove(args.env_file, args.name)
    else:
        cmd_secret(args.env_file)


if __name__ == "__main__":
    try:
        main()
    except json.JSONDecodeError as exc:
        sys.exit(f"API_USERS in .env is not valid JSON ({exc}); fix it by hand first.")
