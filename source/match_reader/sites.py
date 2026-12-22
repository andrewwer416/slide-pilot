"""Keep anonymous sites inspectable without presenting them as labels."""

from . import decision
from .inventory import token


def finalize(lines, rows, network, observations, details, uncertain=False):
    unread, placed = [], []
    index = {}
    for i, site in enumerate(lines):
        if not site.get("text"):
            unread.append({k: site[k] for k in ("box", "role", "surface") if k in site})
            continue
        index[i] = len(placed)
        placed.append(site)
    verified = []
    for row in rows:
        a, b = row["a"], row["b"]
        if a not in index:
            continue
        if b is not None and b not in index:
            if not network:
                verified.append(dict(a=index[a], b=None, reason="ambiguous"))
            continue
        verified.append(dict(row, a=index[a], b=index.get(b)))
    names = {token(v["text"]) for v in placed}
    missing = [w for w in observations if token(w) not in names]
    partial = bool(
        uncertain
        or missing
        or unread
        or any(r["reason"] not in ("matched", "unconnected") for r in verified)
    )
    state = (
        "unresolved"
        if not verified
        else "partial"
        if partial
        else "network"
        if network
        else "matched"
    )
    return dict(
        lines=placed,
        rows=verified,
        pairs=decision.format_pairs(placed, verified),
        state=state,
        evidence="image",
        incomplete=partial,
        unplaced=missing,
        unread_sites=unread,
        inspection=details,
    )
