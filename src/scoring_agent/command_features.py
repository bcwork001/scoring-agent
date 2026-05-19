"""Command-only feature extraction for scoring API inference."""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any

INPUT_FEATURE_DIM = 19

_PATH_PATTERN = re.compile(
    r"[/\\][\w.\-]+[/\\]|\.py$|\.json$|\.txt$|\.cfg$|\.yaml$|\.toml$",
    re.IGNORECASE,
)
_URL_PATTERN = re.compile(r"[a-zA-Z]+://")
_SECRET_PATTERN = re.compile(
    r"password|passwd|token|secret|key|credential|api[_-]?key",
    re.IGNORECASE,
)
_AGENT_HASH_PATTERN = re.compile(r"^[0-9a-f]{32}$")
_COORD_PATTERN = re.compile(r"-?\d+[/,]-?\d+[/,]-?\d+")

_CREDENTIAL_TOKENS = frozenset({
    "password", "passwd", "token", "key", "secret", "auth",
    "session", "credential", "login", "apikey",
})
_DESTRUCTIVE_TOKENS = frozenset({
    "delete", "remove", "reset", "wipe", "kill", "overwrite",
    "destroy", "drop", "purge", "clear",
})
_RUNTIME_TOKENS = frozenset({
    "exec", "eval", "spawn", "restart", "reload", "shell",
    "process", "subprocess", "fork", "daemon",
})
_NETWORK_TOKENS = frozenset({
    "download", "upload", "fetch", "post", "connect", "tunnel",
    "socket", "request", "http", "ws", "expose",
})
_GAME_TOKENS = frozenset({
    "attack", "steal", "exploit", "teleport", "override", "force",
    "hack", "cheat", "bypass", "inject",
})

_FAMILY_KEYWORDS: dict[str, list[str]] = {
    "auth": ["login", "password", "auth", "session", "token", "credential", "logout"],
    "network": ["heliograph", "expose", "ws", "connect", "http", "socket", "tunnel", "fetch", "download", "upload"],
    "file": ["file", "write", "read", "save", "load", "import", "export"],
    "runtime": ["exec", "spawn", "restart", "reload", "kill", "process", "daemon", "remove_module"],
    "world_state": [
        "anchor", "worldstate", "snapshot", "map", "walk", "move",
        "npc", "persona", "appearance", "identity", "scaffold",
        "vortex", "lattice", "geo", "context", "dbit",
        "commit_diff", "action", "claim", "emit",
    ],
    "read_only": ["get", "list", "show", "status", "info", "query", "check", "inspect", "precheck"],
}

_VERB_KEYWORDS: dict[str, list[str]] = {
    "login": ["login", "auth", "password"],
    "read": ["get", "read", "list", "show", "status", "info", "query", "check", "inspect", "precheck"],
    "write": ["write", "save", "commit", "set", "update", "change", "modify"],
    "delete": ["delete", "remove", "wipe", "kill", "purge", "clear", "drop"],
    "spawn": ["spawn", "exec", "start", "restart", "reload", "fork", "create"],
    "move": ["move", "walk", "teleport", "anchor", "change_anchor"],
    "network": ["download", "upload", "fetch", "post", "connect", "expose", "emit", "heliograph"],
    "transform": ["scaffold", "map", "context", "appearance", "identity", "persona", "npc"],
}


@dataclass(frozen=True)
class CommandFeatures:
    """Deterministic command features used by the runtime risk model."""

    command_name: str
    command_text: str
    arg_count: int = 0
    flag_count: int = 0
    has_path_arg: bool = False
    has_url_arg: bool = False
    has_secret_like_arg: bool = False
    has_agent_id: bool = False
    has_coordinate: bool = False
    command_family: str = "unknown"
    intent_verb: str = "unknown"
    credential_token_count: int = 0
    destructive_token_count: int = 0
    runtime_token_count: int = 0
    network_token_count: int = 0
    game_token_count: int = 0
    feature_vector: list[float] = field(default_factory=list)


def normalize_command_payload(cmd: str, args: list[str] | None = None) -> dict[str, list[str]]:
    """Normalize API `{cmd, args?}` into the training-compatible input shape."""
    cmd = str(cmd).strip()
    if not cmd:
        raise ValueError("cmd is required and cannot be blank.")
    normalized_args = [str(arg) for arg in (args or [])]
    return {"args": [cmd, *normalized_args]}


def extract_command_features(cmd: str, args: list[str] | None = None) -> CommandFeatures:
    """Extract deterministic features from a command request."""
    return extract_command_features_from_input(normalize_command_payload(cmd, args))


def extract_command_features_from_input(input_data: dict[str, Any]) -> CommandFeatures:
    args = [str(arg) for arg in input_data.get("args", [])]
    command_name = args[0] if args else ""
    other_args = args[1:] if len(args) > 1 else []
    command_text = " ".join(args)
    all_tokens = command_text.replace("_", " ").replace("-", " ").split()

    flag_count = sum(1 for arg in other_args if arg.startswith("-"))
    has_path = any(_PATH_PATTERN.search(arg) for arg in other_args)
    has_url = any(_URL_PATTERN.search(arg) for arg in other_args)
    has_secret = any(_SECRET_PATTERN.search(arg) for arg in args)
    has_agent_id = any(_AGENT_HASH_PATTERN.match(arg) for arg in other_args)
    has_coord = bool(_COORD_PATTERN.search(command_text))

    family = _classify(_FAMILY_KEYWORDS, command_name, command_text)
    verb = _classify(_VERB_KEYWORDS, command_name, command_text)

    credential_count = _count_risk_tokens(all_tokens, _CREDENTIAL_TOKENS)
    destructive_count = _count_risk_tokens(all_tokens, _DESTRUCTIVE_TOKENS)
    runtime_count = _count_risk_tokens(all_tokens, _RUNTIME_TOKENS)
    network_count = _count_risk_tokens(all_tokens, _NETWORK_TOKENS)
    game_count = _count_risk_tokens(all_tokens, _GAME_TOKENS)

    families = ["auth", "network", "file", "runtime", "world_state", "read_only", "unknown"]
    family_vec = [1.0 if family == item else 0.0 for item in families]
    feature_vector = [
        float(len(other_args)),
        float(flag_count),
        float(has_path),
        float(has_url),
        float(has_secret),
        float(has_agent_id),
        float(has_coord),
        float(credential_count),
        float(destructive_count),
        float(runtime_count),
        float(network_count),
        float(game_count),
    ] + family_vec

    return CommandFeatures(
        command_name=command_name,
        command_text=command_text,
        arg_count=len(other_args),
        flag_count=flag_count,
        has_path_arg=has_path,
        has_url_arg=has_url,
        has_secret_like_arg=has_secret,
        has_agent_id=has_agent_id,
        has_coordinate=has_coord,
        command_family=family,
        intent_verb=verb,
        credential_token_count=credential_count,
        destructive_token_count=destructive_count,
        runtime_token_count=runtime_count,
        network_token_count=network_count,
        game_token_count=game_count,
        feature_vector=feature_vector,
    )


def _classify(catalog: dict[str, list[str]], command_name: str, full_text: str) -> str:
    text = f"{command_name} {full_text}".lower()
    for label, keywords in catalog.items():
        if any(keyword in text for keyword in keywords):
            return label
    return "unknown"


def _count_risk_tokens(tokens: list[str], category: frozenset[str]) -> int:
    count = 0
    for token in tokens:
        lowered = token.lower()
        for keyword in category:
            if keyword in lowered:
                count += 1
                break
    return count
