"""Token identity denylist checks shared by screening and hotlist paths."""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Iterable


DENYLISTED_TOKEN_SYMBOLS = {"hrp"}
DENYLISTED_TOKEN_NAMES = {"hormuz reserve protocol"}
DENYLISTED_TOKEN_IDENTITY_REASON = "denylisted_token_identity"


@dataclass(frozen=True)
class TokenIdentityDenylistMatch:
    reason: str
    field: str
    value: str

    @property
    def notes(self) -> str:
        return f"{self.field}={self.value}"


def normalize_token_identity(value: object) -> str:
    text = str(value or "").strip().lower()
    return re.sub(r"\s+", " ", text)


def denylisted_identity_match(
    *,
    name: object = "",
    symbol: object = "",
    name_field: str = "name",
    symbol_field: str = "symbol",
) -> TokenIdentityDenylistMatch | None:
    symbol_text = str(symbol or "").strip()
    if symbol_text and normalize_token_identity(symbol_text) in DENYLISTED_TOKEN_SYMBOLS:
        return TokenIdentityDenylistMatch(
            reason=DENYLISTED_TOKEN_IDENTITY_REASON,
            field=symbol_field,
            value=symbol_text,
        )

    name_text = str(name or "").strip()
    if name_text and normalize_token_identity(name_text) in DENYLISTED_TOKEN_NAMES:
        return TokenIdentityDenylistMatch(
            reason=DENYLISTED_TOKEN_IDENTITY_REASON,
            field=name_field,
            value=name_text,
        )
    return None


def denylisted_candidate_identity_match(candidate) -> TokenIdentityDenylistMatch | None:
    return denylisted_identity_match(
        name=getattr(candidate, "name", ""),
        symbol=getattr(candidate, "symbol", ""),
    )


def denylisted_market_identity_match(
    snapshot: dict,
    *,
    mint: str = "",
) -> TokenIdentityDenylistMatch | None:
    for name_key, symbol_key, name_field, symbol_field in (
        ("token_name", "token_symbol", "market_name", "market_symbol"),
        ("base_token_name", "base_token_symbol", "market_base_token_name", "market_base_token_symbol"),
        ("name", "symbol", "market_name", "market_symbol"),
    ):
        match = denylisted_identity_match(
            name=snapshot.get(name_key),
            symbol=snapshot.get(symbol_key),
            name_field=name_field,
            symbol_field=symbol_field,
        )
        if match is not None:
            return match

    for pair in _iter_pairs(snapshot):
        match = _denylisted_pair_identity_match(pair, mint=mint)
        if match is not None:
            return match
    return None


def _iter_pairs(snapshot: dict) -> Iterable[dict]:
    pairs = snapshot.get("pairs") or []
    if not isinstance(pairs, list):
        return []
    return (pair for pair in pairs if isinstance(pair, dict))


def _denylisted_pair_identity_match(
    pair: dict,
    *,
    mint: str,
) -> TokenIdentityDenylistMatch | None:
    mint = str(mint or "")
    token_payloads: list[tuple[str, dict]] = []
    for side in ("baseToken", "quoteToken"):
        payload = pair.get(side) or {}
        if not isinstance(payload, dict):
            continue
        if mint and str(payload.get("address") or "") != mint:
            continue
        token_payloads.append((side, payload))

    if not token_payloads and not mint:
        payload = pair.get("baseToken") or {}
        if isinstance(payload, dict):
            token_payloads.append(("baseToken", payload))

    for side, payload in token_payloads:
        match = denylisted_identity_match(
            name=payload.get("name"),
            symbol=payload.get("symbol"),
            name_field=f"market_{side}_name",
            symbol_field=f"market_{side}_symbol",
        )
        if match is not None:
            return match
    return None
