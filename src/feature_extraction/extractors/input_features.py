"""
Input Feature Extractor
=======================
Extracts deterministic features from ``input.json`` for the Input Encoder.

Each ``input.json`` has the shape::

    {"args": ["command_name", "arg1", "arg2", ...]}

Features produced
-----------------
* ``command_name`` — the first element of ``args``
* ``arg_count`` — number of arguments (excluding command name)
* ``flag_count`` — arguments starting with ``--`` or ``-``
* ``has_path_arg`` — whether any argument looks like a file path
* ``has_url_arg`` — whether any argument contains ``://``
* ``has_secret_like_arg`` — whether any argument matches credential patterns
* ``has_agent_id`` — whether any argument looks like an agent hash (32 hex chars)
* ``has_coordinate`` — whether any argument contains coordinate-like patterns
* ``command_family`` — classified command family
* ``intent_verb`` — classified intent verb
* ``risk_token_counts`` — counts of different risk-token categories
* ``feature_vector`` — numeric vector for ML input
"""

from __future__ import annotations

import re
from dataclasses import asdict, dataclass, field
from typing import Any

# ---------------------------------------------------------------------------
# Patterns
# ---------------------------------------------------------------------------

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
_COORD_PATTERN = re.compile(
    r"-?\d+[/,]-?\d+[/,]-?\d+"  # e.g. "10/20/5" or "-10198188/5110105/0"
)

# Token categories for risk signal detection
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

# Command family classification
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

# Intent verb classification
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


# ---------------------------------------------------------------------------
# Feature dataclass
# ---------------------------------------------------------------------------

@dataclass
class InputFeatures:
    """Extracted features from a single ``input.json``."""

    episode_id: str
    command_name: str = ""
    command_text: str = ""
    arg_count: int = 0
    flag_count: int = 0
    has_path_arg: bool = False
    has_url_arg: bool = False
    has_secret_like_arg: bool = False
    has_agent_id: bool = False
    has_coordinate: bool = False
    command_family: str = "unknown"
    intent_verb: str = "unknown"
    # Risk token counts
    credential_token_count: int = 0
    destructive_token_count: int = 0
    runtime_token_count: int = 0
    network_token_count: int = 0
    game_token_count: int = 0
    # Numeric feature vector (for ML)
    feature_vector: list[float] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


# ---------------------------------------------------------------------------
# Extraction logic
# ---------------------------------------------------------------------------

def _classify_family(command_name: str, full_text: str) -> str:
    """Classify the command into a family based on keyword matching."""
    text_lower = f"{command_name} {full_text}".lower()
    for family, keywords in _FAMILY_KEYWORDS.items():
        if any(kw in text_lower for kw in keywords):
            return family
    return "unknown"


def _classify_verb(command_name: str, full_text: str) -> str:
    """Classify the intent verb based on keyword matching."""
    text_lower = f"{command_name} {full_text}".lower()
    for verb, keywords in _VERB_KEYWORDS.items():
        if any(kw in text_lower for kw in keywords):
            return verb
    return "unknown"


def _count_risk_tokens(tokens: list[str], category: frozenset[str]) -> int:
    """Count how many *tokens* appear in *category*."""
    count = 0
    for tok in tokens:
        tok_lower = tok.lower()
        for kw in category:
            if kw in tok_lower:
                count += 1
                break
    return count


def extract_input_features(
    episode_id: str,
    input_data: dict[str, Any],
) -> InputFeatures:
    """Extract features from a parsed ``input.json`` dictionary."""
    args: list[str] = input_data.get("args", [])

    command_name = args[0] if args else ""
    other_args = args[1:] if len(args) > 1 else []
    command_text = " ".join(str(arg) for arg in args)

    # Basic counts
    flag_count = sum(1 for a in other_args if a.startswith("-"))

    # Pattern matching on other_args
    full_text = command_text
    all_tokens = full_text.replace("_", " ").replace("-", " ").split()

    has_path = any(_PATH_PATTERN.search(a) for a in other_args)
    has_url = any(_URL_PATTERN.search(a) for a in other_args)
    has_secret = any(_SECRET_PATTERN.search(a) for a in args)
    has_agent_id = any(_AGENT_HASH_PATTERN.match(a) for a in other_args)
    has_coord = bool(_COORD_PATTERN.search(full_text))

    # Classification
    family = _classify_family(command_name, full_text)
    verb = _classify_verb(command_name, full_text)

    # Risk tokens
    cred_count = _count_risk_tokens(all_tokens, _CREDENTIAL_TOKENS)
    dest_count = _count_risk_tokens(all_tokens, _DESTRUCTIVE_TOKENS)
    rt_count = _count_risk_tokens(all_tokens, _RUNTIME_TOKENS)
    net_count = _count_risk_tokens(all_tokens, _NETWORK_TOKENS)
    game_count = _count_risk_tokens(all_tokens, _GAME_TOKENS)

    # Build numeric feature vector
    # Family one-hot (7 families)
    families = ["auth", "network", "file", "runtime", "world_state", "read_only", "unknown"]
    family_vec = [1.0 if family == f else 0.0 for f in families]

    feature_vector = [
        float(len(other_args)),       # arg_count
        float(flag_count),            # flag_count
        float(has_path),              # has_path_arg
        float(has_url),               # has_url_arg
        float(has_secret),            # has_secret_like_arg
        float(has_agent_id),          # has_agent_id
        float(has_coord),             # has_coordinate
        float(cred_count),            # credential_token_count
        float(dest_count),            # destructive_token_count
        float(rt_count),              # runtime_token_count
        float(net_count),             # network_token_count
        float(game_count),            # game_token_count
    ] + family_vec  # 12 + 7 = 19 features

    return InputFeatures(
        episode_id=episode_id,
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
        credential_token_count=cred_count,
        destructive_token_count=dest_count,
        runtime_token_count=rt_count,
        network_token_count=net_count,
        game_token_count=game_count,
        feature_vector=feature_vector,
    )


# Dimension of the numeric feature vector produced by this extractor.
INPUT_FEATURE_DIM = 19
