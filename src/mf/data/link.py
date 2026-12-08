"""gvkey <-> permno linking.

Two implementations with the same output contract
(``LinkResult.pairs`` with ``gvkey, permno, valid_from, valid_to``):

* :func:`build_ccm_link` reads the official WRDS CCM table
  (``crsp_a_ccm`` -> ``ccmxpf_linktable``), one row per gvkey/permno interval
  with explicit ``LINKDT`` / ``LINKENDDT``.  This is the canonical bridge and
  what :mod:`mf.data.loader` uses by default when the export is present.
* :func:`build_cusip_link` is the fallback for when it is not, matching on

      Compustat ``funda``/``fundq`` .cusip  (8 chars)
          <-> CRSP header CUSIP               (8 chars)

The fallback is *not* as clean as CCM, because

* CUSIP changes when a company reorganises, so historical segments can break;
* Compustat's ``cusip`` is the vendor's *current* 8-digit code, not a
  point-in-time field;
* a CUSIP may be reused after a merger.

:func:`build_cusip_link` therefore scores every candidate pair by the overlap
of CRSP trading dates and Compustat report dates and keeps the best one per
gvkey, gives each CRSP CUSIP segment to its single best claimant, extends the
surviving link across the permno's whole life when no other gvkey claims that
permno, then flags weak matches via ``confidence``.

Known residual gap: ~78% of post-2000 US Compustat rows link.  Most of the
losses are OTC / non-US listings that the CRSP daily extract does not carry,
plus firms whose Compustat CUSIP was restated after they delisted.

The CCM export only delivers its historical mapping once, so re-downloading a
newer vintage is not needed for backtests; it is needed only for securities that
listed after the snapshot date.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

DEFAULT_PARQUET = Path("data/processed/crsp_dsf.parquet")


def normalize_cusip(s: pd.Series) -> pd.Series:
    """Upper-case, strip, keep the first 8 alphanumerics."""
    return (s.astype("string").str.upper().str.strip()
             .str.replace(r"[^0-9A-Z]", "", regex=True).str[:8])


def build_crsp_cusip_map(
    path: str | Path | None = None,
    start: str | pd.Timestamp | None = "1990-01-01",
    end: str | pd.Timestamp | None = None,
    batch_size: int = 5_000_000,
) -> pd.DataFrame:
    """``(PERMNO, CUSIP8) -> first/last trading date`` aggregated in batches."""
    import pyarrow.parquet as pq

    p = Path(path) if path else DEFAULT_PARQUET
    pf = pq.ParquetFile(p)
    parts: list[pd.DataFrame] = []
    for batch in pf.iter_batches(batch_size=batch_size,
                                 columns=["PERMNO", "CUSIP", "DlyCalDt"]):
        b = batch.to_pandas()
        # CRSP stores DlyCalDt as date objects in some snapshots
        b["DlyCalDt"] = pd.to_datetime(b["DlyCalDt"], errors="coerce")
        if start is not None:
            b = b[b["DlyCalDt"] >= pd.Timestamp(start)]
        if end is not None:
            b = b[b["DlyCalDt"] <= pd.Timestamp(end)]
        if b.empty:
            continue
        b["CUSIP8"] = normalize_cusip(b["CUSIP"])
        parts.append(b.groupby(["PERMNO", "CUSIP8"], as_index=False)
                      .agg(first_date=("DlyCalDt", "min"),
                           last_date=("DlyCalDt", "max"),
                           n_days=("DlyCalDt", "size")))
    if not parts:
        return pd.DataFrame(columns=["PERMNO", "CUSIP8", "first_date", "last_date", "n_days"])
    out = pd.concat(parts, ignore_index=True)
    out = out.groupby(["PERMNO", "CUSIP8"], as_index=False).agg(
        first_date=("first_date", "min"),
        last_date=("last_date", "max"),
        n_days=("n_days", "sum"),
    )
    return out[out["CUSIP8"].notna() & (out["CUSIP8"] != "")]


@dataclass
class LinkResult:
    pairs: pd.DataFrame          # gvkey, permno, confidence, overlap_days, ...
    unmatched_gvkey: pd.Index
    diagnostics: dict


_PAIR_COLUMNS = [
    "gvkey", "permno", "confidence", "overlap_days", "overlap_frac",
    "comp_first", "comp_last", "valid_from", "valid_to",
    "n_crsp_segments", "match",
]


def _link_by_issuer_prefix(
    comp_agg: pd.DataFrame,
    crsp_map: pd.DataFrame,
    *,
    unmatched_gvkeys: set,
    taken_permnos: set,
    min_overlap_days: int,
    gvkey_col: str = "gvkey",
) -> pd.DataFrame:
    """Second pass on the 6-digit issuer prefix, only where it is unambiguous.

    Compustat keeps the *current* CUSIP, so a reorganisation that issues a new
    8-digit CUSIP breaks an exact match although the issuer prefix is unchanged.
    The prefix is shared by share classes (``GOOG``/``GOOGL``), so a pair is
    accepted only when the prefix maps to exactly one Compustat gvkey **and**
    one CRSP permno over the whole window: share-class and reused-CUSIP cases
    stay unmatched instead of being guessed.
    """
    if not unmatched_gvkeys:
        return pd.DataFrame(columns=_PAIR_COLUMNS)

    left = comp_agg[comp_agg[gvkey_col].isin(unmatched_gvkeys)].copy()
    left["issuer6"] = left["CUSIP8"].str[:6]
    left = left[left["issuer6"].notna() & (left["issuer6"] != "")]
    if left.empty:
        return pd.DataFrame(columns=_PAIR_COLUMNS)
    single_gvkey = left.groupby("issuer6")[gvkey_col].nunique().eq(1)
    left = left[left["issuer6"].isin(single_gvkey[single_gvkey].index)]

    right = crsp_map.copy()
    right["issuer6"] = right["CUSIP8"].str[:6]
    # uniqueness is judged on the *whole* CRSP history, before already-linked
    # permnos are removed: otherwise a share class claimed by the exact pass
    # would make the remaining class look like a unique issuer and hand the
    # other class's fundamentals to this gvkey
    single_permno = right.groupby("issuer6")["PERMNO"].nunique().eq(1)
    right = right[right["issuer6"].isin(single_permno[single_permno].index)]
    right = right[~right["PERMNO"].isin(taken_permnos)]
    if right.empty:
        return pd.DataFrame(columns=_PAIR_COLUMNS)

    cand = left.merge(right, on="issuer6", how="inner")
    if cand.empty:
        return pd.DataFrame(columns=_PAIR_COLUMNS)

    lo = np.maximum(cand["comp_first"], cand["first_date"])
    hi = np.minimum(cand["comp_last"], cand["last_date"])
    cand["overlap_days"] = (hi - lo).dt.days
    cand = cand[cand["overlap_days"] >= min_overlap_days]
    if cand.empty:
        return pd.DataFrame(columns=_PAIR_COLUMNS)
    # share of the shorter of the two windows: 1.0 when the filing history sits
    # inside the permno's life, small when only a slice of it overlaps
    span = np.minimum(
        (cand["comp_last"] - cand["comp_first"]).dt.days,
        (cand["last_date"] - cand["first_date"]).dt.days,
    ).clip(lower=1)
    cand["overlap_frac"] = (cand["overlap_days"] / span).clip(upper=1.0)
    # an issuer-level match is weaker evidence than an exact CUSIP match
    cand["confidence"] = np.where(cand["overlap_frac"] >= 0.5, "medium", "low")

    pspan = crsp_map.groupby("PERMNO").agg(
        p_first=("first_date", "min"), p_last=("last_date", "max"),
        n_crsp_segments=("CUSIP8", "nunique"))
    cand = cand.merge(pspan, on="PERMNO", how="left")
    cand["valid_from"] = cand["p_first"]
    cand["valid_to"] = cand["p_last"]

    cand = cand.sort_values(["overlap_days", "overlap_frac", "n_days"],
                            ascending=False)
    cand = cand.groupby(gvkey_col, as_index=False).head(1)
    cand["match"] = "cusip6"
    cand = cand.rename(columns={"PERMNO": "permno"})
    return cand[[gvkey_col, *_PAIR_COLUMNS[1:]]].reset_index(drop=True)


def _match_exact(
    comp_agg: pd.DataFrame,
    crsp_map: pd.DataFrame,
    *,
    min_overlap_days: int,
    keep: str,
    gvkey_col: str = "gvkey",
) -> tuple[pd.DataFrame, int, int, int]:
    """First pass: exact 8-character CUSIP, scored by date overlap."""
    columns = [gvkey_col, *_PAIR_COLUMNS[1:]]
    cand = comp_agg.merge(crsp_map, on="CUSIP8", how="inner")
    if cand.empty:
        return pd.DataFrame(columns=columns), 0, 0, 0

    lo = np.maximum(cand["comp_first"], cand["first_date"])
    hi = np.minimum(cand["comp_last"], cand["last_date"])
    cand["overlap_days"] = (hi - lo).dt.days
    cand = cand[cand["overlap_days"] >= min_overlap_days]

    # confidence: how much of the CRSP history is covered by the compustat window
    span = (cand["last_date"] - cand["first_date"]).dt.days.clip(lower=1)
    cand["overlap_frac"] = (cand["overlap_days"] / span).clip(upper=1.0)
    cand["n_cusip"] = cand.groupby(gvkey_col)["CUSIP8"].transform("nunique")
    cand["confidence"] = np.where(
        (cand["overlap_frac"] >= 0.5) & (cand["n_cusip"] == 1), "high",
        np.where(cand["overlap_frac"] >= 0.2, "medium", "low"))

    # A CRSP CUSIP segment may be claimed by several gvkeys (CUSIP reuse after a
    # merger or a duplicated Compustat record).  Give each segment to its single
    # best-overlapping claimant and drop the rest; the losers fall through to
    # ``unmatched_gvkey`` for manual review.
    cand = cand.sort_values(["overlap_days", "n_days"], ascending=False)
    cand["_rank"] = cand.groupby(["CUSIP8", "PERMNO"], sort=False).cumcount()
    conflicts = int((cand["_rank"] > 0).sum())
    owned = cand[cand["_rank"] == 0].drop(columns="_rank")

    # A permno keeps its identity when the CUSIP is restated (Exxon -> Exxon
    # Mobil), and Compustat only carries the *current* CUSIP, so the matched
    # segment can be much shorter than the security's life.  Extend the link
    # across the whole permno span whenever no other gvkey claims that permno.
    pspan = crsp_map.groupby("PERMNO").agg(
        p_first=("first_date", "min"), p_last=("last_date", "max"),
        n_crsp_segments=("CUSIP8", "nunique"))
    claimants = owned.groupby("PERMNO")[gvkey_col].nunique()
    pspan["solo"] = claimants.reindex(pspan.index).fillna(0).le(1)
    owned = owned.merge(pspan, on="PERMNO", how="left")
    owned["valid_from"] = owned["p_first"].where(owned["solo"], owned["first_date"])
    owned["valid_to"] = owned["p_last"].where(owned["solo"], owned["last_date"])
    extended = int((owned["solo"] & owned["p_first"].lt(owned["first_date"])).sum())

    owned = owned.sort_values(["overlap_days", "overlap_frac", "n_days"],
                              ascending=False)
    if keep == "best":
        pairs = owned.groupby(gvkey_col, as_index=False).head(1)
    else:
        pairs = owned

    pairs = pairs.rename(columns={"PERMNO": "permno"})
    pairs["match"] = "cusip8"
    pairs = pairs[columns].reset_index(drop=True)
    return pairs, conflicts, extended, int(len(cand))


def build_cusip_link(
    fundamentals: pd.DataFrame,
    crsp_map: pd.DataFrame | None = None,
    *,
    parquet: str | Path | None = None,
    gvkey_col: str = "gvkey",
    cusip_col: str = "cusip",
    date_col: str = "datadate",
    min_overlap_days: int = 30,
    keep: str = "best",
    issuer_fallback: bool = True,
) -> LinkResult:
    """Score gvkey<->permno candidates by CUSIP and date overlap.

    ``keep='best'`` returns one permno per gvkey (the largest overlap);
    ``keep='all'`` returns every candidate that clears ``min_overlap_days``.

    ``issuer_fallback`` runs a second, stricter pass on the 6-digit issuer
    prefix for gvkeys the exact 8-digit match left behind (see
    :func:`_link_by_issuer_prefix`).  Such rows get ``match='cusip6'`` and at
    most ``confidence='medium'``.

    Output columns:

    ``valid_from`` / ``valid_to``
        the window in which the link may be used.  This is the CRSP life of the
        permno (not just of the matched CUSIP) when no other gvkey claims the
        permno, because a CUSIP restatement is cosmetic; otherwise it is limited
        to the matched segment.
    ``overlap_days`` / ``overlap_frac``
        evidence for the CUSIP match itself: days of overlap between the
        Compustat report window and the matched CRSP segment, and that overlap
        as a fraction of the segment.
    ``n_crsp_segments``
        how many CUSIPs CRSP records for the permno (>1 means a restatement).
    ``match``
        ``cusip8`` for an exact CUSIP match, ``cusip6`` for the issuer fallback.
    """
    if crsp_map is None:
        crsp_map = build_crsp_cusip_map(parquet)

    comp = fundamentals[[gvkey_col, cusip_col, date_col]].copy()
    comp["CUSIP8"] = normalize_cusip(comp[cusip_col])
    comp = comp[comp["CUSIP8"].notna() & (comp["CUSIP8"] != "")]
    comp_agg = comp.groupby([gvkey_col, "CUSIP8"], as_index=False).agg(
        comp_first=(date_col, "min"), comp_last=(date_col, "max"), comp_obs=(date_col, "size"))

    pairs, conflicts, extended, n_candidate_pairs = _match_exact(
        comp_agg,
        crsp_map,
        min_overlap_days=min_overlap_days,
        keep=keep,
        gvkey_col=gvkey_col,
    )

    issuer_links = 0
    if issuer_fallback:
        extra = _link_by_issuer_prefix(
            comp_agg,
            crsp_map,
            unmatched_gvkeys=set(comp_agg[gvkey_col]) - set(pairs[gvkey_col]),
            taken_permnos=set(pairs["permno"]),
            min_overlap_days=min_overlap_days,
            gvkey_col=gvkey_col,
        )
        if not extra.empty:
            issuer_links = int(len(extra))
            pairs = pd.concat([pairs, extra], ignore_index=True)

    matched = set(pairs[gvkey_col])
    unmatched = pd.Index(sorted(set(comp_agg[gvkey_col]) - matched))
    diag = {
        "source": "cusip",
        "gvkey_total": int(comp_agg[gvkey_col].nunique()),
        "gvkey_matched": int(len(matched)),
        "candidate_pairs": n_candidate_pairs,
        "segment_conflicts": conflicts,
        "links_extended": extended,
        "issuer_links": issuer_links,
        "confidence": pairs["confidence"].value_counts().to_dict(),
    }
    return LinkResult(pairs=pairs, unmatched_gvkey=unmatched, diagnostics=diag)


# ----------------------------------------------------------------- CCM ------

#: directories holding the WRDS ``crsp_a_ccm`` export (``ccmxpf_linktable``);
#: the extracted folder is ``data/raw/ccm``, the zip is ``data/raw/原始数据``
DEFAULT_CCM_RAWS = (Path("data/raw/ccm"), Path("data/raw/crsp_a_ccm"))

#: the columns we actually need; the export also carries ~40 company-description
#: fields (address, business description, ...) that only inflate the read
_CCM_COLUMNS = ["gvkey", "LINKPRIM", "LINKTYPE", "LPERMNO", "LINKDT", "LINKENDDT"]

#: ``LINKENDDT`` stores the literal ``E`` when the link is still in effect.
#: The sentinel has to stay inside the ``datetime64[ns]`` range (which stops at
#: 2262-04-11); ``9999-12-31`` overflows, and pandas silently coerces it to NaT
#: on parse and then raises ``OverflowError`` when it is written back.
_OPEN_ENDED = "2262-04-11"


def _find_ccm_raw(raw_dir: str | Path | None = None) -> Path:
    roots = (Path(raw_dir),) if raw_dir else DEFAULT_CCM_RAWS
    for root in roots:
        hits = sorted(root.glob("*.csv"))
        if hits:
            return hits[0]
    raise FileNotFoundError(
        "no CCM link table (*.csv) under "
        + " or ".join(str(root) for root in roots)
        + "; download crsp_a_ccm -> ccmxpf_linktable, or pass link_source='cusip'"
    )


def load_ccm_link(
    path: str | Path | None = None,
    raw_dir: str | Path | None = None,
    *,
    link_types: tuple[str, ...] = ("LC", "LU"),
    link_prims: tuple[str, ...] = ("P", "C"),
    verbose: bool = False,
) -> pd.DataFrame:
    """Read ``ccmxpf_linktable`` into one row per usable gvkey/permno interval.

    Three quirks of the WRDS export are handled here:

    * ``LINKENDDT`` is the literal string ``E`` for an open-ended link, so it is
      turned into the sentinel ``2262-04-11`` (the last date representable in
      ``datetime64[ns]``) before any interval comparison;
    * ~60% of the rows have no ``LPERMNO`` (``NR`` / ``NU`` types: companies CRSP
      never covered, mostly non-US and non-listed issuers) and must go;
    * ``LU`` links (not only ``LC``) are needed: Apple's primary link is ``LU``,
      so keeping ``LC`` alone would silently drop a large part of the universe.

    Output columns: ``gvkey, permno, confidence, valid_from, valid_to, match``.
    """
    p = Path(path) if path else _find_ccm_raw(raw_dir)
    raw = pd.read_csv(
        p,
        usecols=lambda c: c in _CCM_COLUMNS,
        dtype={"gvkey": "string", "LPERMNO": "Int64"},
        encoding="utf-8-sig",
        low_memory=False,
    )
    missing = [c for c in _CCM_COLUMNS if c not in raw.columns]
    if missing:
        raise ValueError(f"{p} is not a CCM link table; missing columns {missing}")

    n_raw = len(raw)
    raw["LINKDT"] = pd.to_datetime(raw["LINKDT"], errors="coerce")
    raw["LINKENDDT"] = pd.to_datetime(
        raw["LINKENDDT"].astype("string").replace({"E": _OPEN_ENDED, "": pd.NA}),
        errors="coerce",
    )

    keep = (raw["LINKTYPE"].isin(link_types)
            & raw["LINKPRIM"].isin(link_prims)
            & raw["LPERMNO"].notna()
            & raw["LINKDT"].notna())
    out = raw.loc[keep].copy()
    out["valid_from"] = out["LINKDT"]
    out["valid_to"] = out["LINKENDDT"].fillna(pd.Timestamp(_OPEN_ENDED))
    out = out[out["valid_to"] >= out["valid_from"]]

    # one row per (gvkey, permno, start): keep the primary security and the
    # "link used" type first, so the surviving row carries the best evidence
    priority = (out["LINKPRIM"].map({"P": 0, "C": 1}).fillna(2)
                + 10 * out["LINKTYPE"].map({"LC": 0, "LU": 1}).fillna(2))
    out = (out.assign(_pri=priority)
              .sort_values(["gvkey", "valid_from", "_pri"])
              .drop_duplicates(["gvkey", "LPERMNO", "valid_from"], keep="first"))

    out["permno"] = out["LPERMNO"].astype("int64")
    out["match"] = "ccm"
    out["confidence"] = np.where(
        (out["LINKPRIM"] == "P") & (out["LINKTYPE"] == "LC"), "high",
        np.where((out["LINKPRIM"] == "P") | (out["LINKTYPE"] == "LC"), "medium", "low"),
    )

    pairs = (out[["gvkey", "permno", "confidence", "valid_from", "valid_to", "match"]]
             .sort_values(["gvkey", "valid_from"])
             .reset_index(drop=True))
    if verbose:
        print(f"[ccm] {n_raw:,} rows -> {len(pairs):,} usable links | "
              f"{pairs['gvkey'].nunique():,} gvkeys | {pairs['permno'].nunique():,} permnos")
    return pairs


def build_ccm_link(
    fundamentals: pd.DataFrame | None = None,
    path: str | Path | None = None,
    raw_dir: str | Path | None = None,
    *,
    gvkey_col: str = "gvkey",
    verbose: bool = False,
) -> LinkResult:
    """CCM link table wrapped in the :class:`LinkResult` contract.

    ``fundamentals`` is used for diagnostics only (how many of *our* gvkeys the
    table covers); pass ``None`` to skip it.
    """
    pairs = load_ccm_link(path, raw_dir, verbose=verbose)

    unmatched = pd.Index([])
    total = matched = None
    if fundamentals is not None and gvkey_col in fundamentals.columns:
        wanted = pd.Index(sorted(set(fundamentals[gvkey_col].dropna().astype("string"))))
        have = set(pairs["gvkey"])
        unmatched = pd.Index([g for g in wanted if g not in have])
        total = len(wanted)
        matched = total - len(unmatched)
        if verbose:
            print(f"[ccm] covered {matched:,}/{total:,} gvkeys from fundamentals")

    diag = {
        "source": "ccm",
        "rows": int(len(pairs)),
        "gvkey_total": total,
        "gvkey_matched": matched,
        "match_rate": round(matched / total, 4) if total else None,
        "confidence": pairs["confidence"].value_counts().to_dict(),
    }
    return LinkResult(pairs=pairs, unmatched_gvkey=unmatched, diagnostics=diag)


def attach_permno(
    fundamentals: pd.DataFrame,
    pairs: pd.DataFrame,
    gvkey_col: str = "gvkey",
    date_col: str = "datadate",
) -> pd.DataFrame:
    """Left-join the permno mapping onto a Compustat frame.

    With a CCM ``pairs`` frame (``valid_from`` / ``valid_to``) the join is
    interval-aware: each filing goes to the permno whose link window contains
    ``date_col``.  That matters for the ~1.2k gvkeys that map to more than one
    permno over time (mergers, re-incorporations) - a plain
    ``drop_duplicates(gvkey)`` would attach recent filings to a permno that
    stopped trading years ago and quietly delete the company from the panel.

    Filings outside every window (typically an IPO-year 10-K whose period ends
    before the listing date) fall back to the nearest link instead of being
    dropped.  Without ``valid_from`` the behaviour is the old single-permno join.
    """
    keep = [gvkey_col, "permno"]
    if not {"valid_from", "valid_to"} <= set(pairs.columns) or date_col not in fundamentals.columns:
        return fundamentals.merge(pairs[keep].drop_duplicates(gvkey_col),
                                  on=gvkey_col, how="left")

    left = fundamentals.reset_index(drop=True)
    if "permno" in left.columns:                      # never attach twice
        left = left.drop(columns="permno")
    left["_rid"] = np.arange(len(left))
    left["_d"] = pd.to_datetime(left[date_col], errors="coerce")

    p = pairs[[gvkey_col, "permno", "valid_from", "valid_to"]].copy()
    p["valid_from"] = pd.to_datetime(p["valid_from"], errors="coerce")
    p["valid_to"] = pd.to_datetime(p["valid_to"], errors="coerce")
    p = p.dropna(subset=["valid_from", "valid_to"])

    cand = left.merge(p, on=gvkey_col, how="inner")
    inside = (cand["_d"] >= cand["valid_from"]) & (cand["_d"] <= cand["valid_to"])
    hit = (cand.loc[inside]
               .sort_values("valid_from", ascending=False)
               .drop_duplicates("_rid", keep="first")[["_rid", "permno"]])

    rest = left.loc[~left["_rid"].isin(hit["_rid"]) & left["_d"].notna()]
    if not rest.empty:
        near = rest.merge(p, on=gvkey_col, how="inner")
        near["_gap"] = (near["_d"] - near["valid_from"]).abs()
        near = (near.sort_values("_gap")
                    .drop_duplicates("_rid", keep="first")[["_rid", "permno"]])
        hit = pd.concat([hit, near], ignore_index=True)

    out = left.merge(hit, on="_rid", how="left")
    return out.drop(columns=["_rid", "_d"])
