#!/usr/bin/env python3
"""
Legacy Survey Tractor host-position lookup (a reference position for the nuclear test).

iinuclear's own reference is the SDSS / PS1-stack catalogue position.  This module gives the
same two numbers -- (ra, dec) of the host centre and a 1-sigma position error in arcsec --
from the Legacy Surveys Tractor catalogue, so they can be handed straight to
iinuclear.utils.check_nuclear().  It has no dependency on the scan, so it can be tried alone:

    python ls_reference.py --smoke          # does the service answer, and are the column names right?

Service: NOIRLab Astro Data Lab SQL (q3c cone search) through its REST endpoint with plain
         `requests` -- do NOT install astro-datalab, it pins old numpy/pandas/astropy/pyvo.
Tables : ls_dr10.tractor (DECam grz(+i), south), ls_dr9.tractor (adds BASS/MzLS in the north).

Error model (chosen by the user): error = sqrt(formal_tractor^2 + LS_FLOOR_ARCSEC^2) with
LS_FLOOR_ARCSEC = 0.2" -- double the 0.1" systematic iinuclear adds to the SDSS/PS1 scatter,
because Tractor's single joint-fit position has a much smaller formal error than that scatter.
"""
import argparse
import io
import sys
import threading
import time

import numpy as np

DATALAB_SQL = "https://datalab.noirlab.edu/query/query"     # Data Lab Query Manager
ANON_TOKEN = "anonymous.0.0.anon_access"                    # Data Lab's anonymous token (from the astro-datalab source)
# DR10's table already contains the northern (BASS/MzLS) data -- at M81, Dec +69, DR9 and DR10 returned
# the same rows -- and DR10 is deeper where both exist, so DR9 would only add a wasted query when
# there is no coverage.  (ls_dr11.tractor also exists on Data Lab; not evaluated.)
TABLES = ("ls_dr10.tractor",)                       # tried in this order; first with a host wins
SEARCH_RADIUS_ARCSEC = 3.0                          # same cone iinuclear uses for SDSS / PS1
LS_FLOOR_ARCSEC = 0.2                               # systematic floor added in quadrature
# Unit of Tractor's ra_ivar / dec_ivar. My recollection of the LS data model is 1/deg^2 with NO
# cos(dec) term in ra_ivar; --smoke prints the implied errors under both readings so this can be
# checked against reality (the formal error should come out ~0.01-0.1" for a bright source).
IVAR_UNIT = "deg"
HTTP_TIMEOUT = 120
RETRIES = 2                 # attempts per query for transient failures (timeouts, 5xx)
RETRY_SLEEP = 4.0           # seconds before the 2nd attempt
_DL_SLOTS = threading.BoundedSemaphore(4)    # at most 4 requests in flight, however many scan threads

# Columns the lookup relies on (matched case-insensitively against what the table really has).
WANT = ("ra", "dec", "ra_ivar", "dec_ivar", "type", "brick_primary", "maskbits", "flux_r",
        "shape_r", "ls_id", "release")


# --------------------------------------------------------------------------- #
#  Data Lab access
# --------------------------------------------------------------------------- #
def _frame_from_csv(text):
    import pandas as pd
    df = pd.read_csv(io.StringIO(text))
    df.columns = [c.strip().lower() for c in df.columns]
    return df


def datalab_query(sql, timeout=HTTP_TIMEOUT):
    """Run an SQL query on Data Lab; returns (DataFrame with lower-cased column names, "rest").
    This is the request the official `astro-datalab` client makes for a synchronous anonymous
    query (read from its source: GET <root>/query/query with the X-DL-AuthToken header), done
    with `requests` so that nothing has to be installed -- the client pins old numpy / pandas /
    astropy / pyvo, which breaks this project's environment. Raises RuntimeError on any failure
    (network, HTTP error, or an "Error ..." body)."""
    import requests
    params = {"sql": sql, "ofmt": "csv", "out": "None", "async": "False", "drop": "False",
              "profile": "default"}
    headers = {"Content-Type": "text/ascii", "X-DL-TimeoutRequest": str(int(timeout)),
               "X-DL-AuthToken": ANON_TOKEN}
    last = None
    for attempt in range(RETRIES):
        if attempt:
            time.sleep(RETRY_SLEEP)
        try:
            with _DL_SLOTS:
                r = requests.get(DATALAB_SQL, params=params, headers=headers, timeout=timeout + 15)
        except Exception as exc:                        # network / timeout: worth another try
            last = f"Data Lab {type(exc).__name__}: {str(exc)[:300]}"
            continue
        body = r.text
        if r.status_code >= 500:                        # server-side hiccup: worth another try
            last = f"Data Lab HTTP {r.status_code}: {body[:300].strip()}"
            continue
        if r.status_code != 200 or body.lstrip().lower().startswith(("error", "<")):
            raise RuntimeError(f"Data Lab HTTP {r.status_code}: {body[:300].strip()}")    # not transient
        try:
            return _frame_from_csv(body), "rest"
        except Exception as exc:                        # not CSV: e.g. an HTML or text notice
            raise RuntimeError(f"Data Lab returned something unparsable: {body[:200].strip()!r} ({exc})")
    raise RuntimeError(last or "Data Lab: no answer")


def tractor_cone(ra, dec, radius_arcsec=SEARCH_RADIUS_ARCSEC, table="ls_dr10.tractor"):
    """All Tractor rows within radius of (ra, dec): DataFrame (lower-case columns). Empty frame
    = the service answered and there is no source there. Raises RuntimeError on service failure."""
    sql = (f"SELECT * FROM {table} WHERE "
           f"q3c_radial_query(ra, dec, {ra:.8f}, {dec:.8f}, {radius_arcsec / 3600.0:.10f})")
    df, _how = datalab_query(sql)
    return df


GAIA_TABLE = "gaia_dr3.gaia_source"                  # Gaia DR3 as hosted by Data Lab (independent of ESA and CDS)
GAIA_COLUMNS = ("source_id", "ra", "dec", "pmra", "pmdec", "pmra_error", "pmdec_error",
                "parallax", "parallax_error", "phot_g_mean_mag")


def gaia_cone(ra, dec, radius_arcsec=2.0, table=GAIA_TABLE):
    """Gaia DR3 sources within radius of (ra, dec) from Data Lab: DataFrame (lower-case columns).
    Empty frame = the service answered and there is no source. Raises RuntimeError on service failure."""
    sql = (f"SELECT {', '.join(GAIA_COLUMNS)} FROM {table} WHERE "
           f"q3c_radial_query(ra, dec, {ra:.8f}, {dec:.8f}, {radius_arcsec / 3600.0:.10f})")
    df, _how = datalab_query(sql)
    return df


# --------------------------------------------------------------------------- #
#  Host choice and position error
# --------------------------------------------------------------------------- #
def _truthy(v):
    return str(v).strip().lower() in ("t", "true", "1", "1.0")


def formal_error_arcsec(row, unit=IVAR_UNIT):
    """Mean per-axis formal position error (arcsec) from Tractor's inverse variances, or 0.0
    if absent / non-positive. (RA error is converted to a true angle with cos(dec).)"""
    try:
        ira, idec = float(row["ra_ivar"]), float(row["dec_ivar"])
        dec = float(row["dec"])
    except (KeyError, TypeError, ValueError):
        return 0.0
    if not (np.isfinite(ira) and np.isfinite(idec) and ira > 0 and idec > 0):
        return 0.0
    if unit == "deg":
        sra, sdec = 3600.0 / np.sqrt(ira), 3600.0 / np.sqrt(idec)
        sra *= np.cos(np.radians(dec))
    else:                                           # 1/arcsec^2
        sra, sdec = 1.0 / np.sqrt(ira), 1.0 / np.sqrt(idec)
    return float(0.5 * (sra + sdec))


def choose_host(df, ra_c, dec_c, radius_arcsec=SEARCH_RADIUS_ARCSEC):
    """Nearest usable Tractor source to (ra_c, dec_c) within radius, or None.
    Usable = brick_primary (when the column exists; avoids the same source twice at brick
    edges) and not type DUP (Gaia-only duplicates in the footprint of large galaxies).
    Returns a dict with the position, the error, and what was picked (so it can be logged)."""
    if df is None or len(df) == 0:
        return None
    d = df
    if "brick_primary" in d.columns:
        d = d[d["brick_primary"].map(_truthy)]
    if "type" in d.columns:
        d = d[d["type"].astype(str).str.strip().str.upper() != "DUP"]
    if len(d) == 0:
        return None
    cosd = np.cos(np.radians(dec_c))
    sep = np.hypot((d["ra"].astype(float) - ra_c) * cosd, d["dec"].astype(float) - dec_c) * 3600.0
    i = int(np.argmin(sep.values))
    if sep.values[i] > radius_arcsec:
        return None
    row = d.iloc[i]
    formal = formal_error_arcsec(row)
    return {
        "ra": float(row["ra"]), "dec": float(row["dec"]),
        "err_arcsec": float(np.hypot(formal, LS_FLOOR_ARCSEC)),
        "formal_arcsec": formal, "sep_arcsec": float(sep.values[i]),
        "type": str(row["type"]).strip() if "type" in d.columns else "?",
        "n_in_cone": int((sep.values <= radius_arcsec).sum()),   # usable sources inside the radius
        "flux_r": float(row["flux_r"]) if "flux_r" in d.columns else np.nan,
        "maskbits": int(row["maskbits"]) if "maskbits" in d.columns and np.isfinite(row["maskbits"]) else 0,
    }


def tractor_reference(ras, decs, tables=TABLES):
    """Reference position for the nuclear test from the median of the detection positions.
    Returns (info_dict_or_None, status) with status 'ok' | 'no_host' | 'service_error'.
    'no_host' means EVERY table answered and has nothing there; if any query failed and no host
    was found the answer is a service error (never a verdict)."""
    ra_c, dec_c = float(np.nanmedian(ras)), float(np.nanmedian(decs))
    last_err = None
    for tbl in tables:
        try:
            df = tractor_cone(ra_c, dec_c, table=tbl)
        except RuntimeError as exc:
            last_err = exc
            continue
        host = choose_host(df, ra_c, dec_c)
        if host is not None:
            host["table"] = tbl
            return host, "ok"
    if last_err is not None:          # no host found, but a table could not be asked: unknown
        print(f"    [Legacy Survey lookup failed: {str(last_err)[:200]}]")
        return None, "service_error"
    return None, "no_host"


def tractor_diagnose(ra, dec, radius_arcsec=30.0, table=TABLES[0]):
    """Why was there no host within 3"?  Counts every Tractor row within `radius_arcsec` (0 rows
    means no coverage / nothing detected at all there) and reports the nearest usable source
    (its separation and type).  Used by compare_references.py, not by the scan."""
    try:
        df = tractor_cone(ra, dec, radius_arcsec=radius_arcsec, table=table)
    except RuntimeError:
        return {"ls_n30": None, "ls_near_sep": np.nan, "ls_near_type": ""}
    host = choose_host(df, ra, dec, radius_arcsec=radius_arcsec)
    return {"ls_n30": int(len(df)),
            "ls_near_sep": host["sep_arcsec"] if host else np.nan,
            "ls_near_type": host["type"] if host else ""}


# --------------------------------------------------------------------------- #
#  Smoke test
# --------------------------------------------------------------------------- #
# (name, ra, dec).  Positions are from memory and only need to be near a galaxy; the test also
# reports sources within 30" so a slightly-off position still tells you the table works.
SMOKE_TARGETS = [
    ("AT2018hyz host (DECam, equatorial)", 151.71196, 1.69283),
    ("AT2019dsg host (DECam, equatorial)", 314.26240, 14.20420),
    ("CDFS field (deep DECam, south)",      53.10000, -27.80000),
    ("M81 area (north, DR9 BASS/MzLS?)",   148.88800, 69.06500),
]


def smoke():
    ok = True
    # Which Legacy Survey tables does Data Lab host? (best effort: tap_schema is standard TAP metadata)
    try:
        t, how = datalab_query("SELECT schema_name, table_name FROM tap_schema.tables "
                               "WHERE schema_name LIKE 'ls_%' ORDER BY schema_name, table_name")
        print(f"Legacy Survey tables on Data Lab (via {how}): "
              + ", ".join(str(b) if str(b).startswith(str(a)) else f"{a}.{b}"
                    for a, b in zip(t['schema_name'], t['table_name'])
                    if str(b).split('.')[-1].startswith(('tractor', 'bricks'))))
    except RuntimeError as exc:
        print(f"(could not list Legacy Survey tables: {str(exc)[:200]})")
    for tbl in TABLES:
        print(f"\n=== {tbl}")
        t0 = time.time()
        try:
            df, how = datalab_query(f"SELECT * FROM {tbl} LIMIT 1")
        except RuntimeError as exc:
            print(f"  !! cannot read the table: {exc}")
            ok = False
            continue
        cols = list(df.columns)
        print(f"  reachable via {how.upper()} in {time.time() - t0:.1f}s; {len(cols)} columns")
        missing = [c for c in WANT if c not in cols]
        print(f"  expected columns present: {[c for c in WANT if c in cols]}")
        if missing:
            print(f"  !! MISSING: {missing}")
            ok = False
            near = [c for c in cols if any(m.split('_')[0] in c for m in missing)]
            print(f"     similarly named columns in the table: {near[:20]}")
        for name, ra, dec in SMOKE_TARGETS:
            try:
                df30 = tractor_cone(ra, dec, radius_arcsec=30.0, table=tbl)
            except RuntimeError as exc:
                print(f"  {name}: query failed: {str(exc)[:200]}")
                ok = False
                continue
            host = choose_host(df30, ra, dec, radius_arcsec=30.0)
            h3 = choose_host(df30, ra, dec, radius_arcsec=SEARCH_RADIUS_ARCSEC)
            print(f"  {name}: {len(df30)} rows within 30\"; host within 3\": "
                  + ("none" if h3 is None else
                     f"type={h3['type']} sep={h3['sep_arcsec']:.2f}\" formal_err={h3['formal_arcsec']:.3f}\" "
                     f"-> err={h3['err_arcsec']:.3f}\" n_in_cone={h3['n_in_cone']}"))
            if host is not None and "ra_ivar" in df30.columns:
                r = df30.iloc[0]
                a = formal_error_arcsec(r, "deg"); b = formal_error_arcsec(r, "arcsec")
                print(f"      ra_ivar={r['ra_ivar']:.4g}: formal error would be {a:.4f}\" if 1/deg^2, "
                      f"{b:.4f}\" if 1/arcsec^2   (a bright source should be ~0.005-0.1\")")
    print("\n" + ("SMOKE TEST OK" if ok else "SMOKE TEST: PROBLEMS FOUND (see '!!' lines above)"))
    return 0 if ok else 1


def smoke_gaia():
    """Is Gaia DR3 on Data Lab usable for the scan's star check? Run: python ls_reference.py --smoke-gaia"""
    ok = True
    t0 = time.time()
    try:
        df = gaia_cone(270.9, -30.0, radius_arcsec=10.0)       # Galactic bulge: always several sources
    except RuntimeError as exc:
        print(f"  !! cannot query {GAIA_TABLE}: {exc}")
        return 1
    miss = [c for c in GAIA_COLUMNS if c not in df.columns]
    print(f"{GAIA_TABLE}: {len(df)} sources within 10\" of the bulge test field in {time.time() - t0:.1f} s; "
          f"columns {list(df.columns)}")
    if miss or len(df) == 0:
        print(f"  !! missing columns {miss}" if miss else "  !! the dense field returned no sources")
        ok = False
    else:
        print(df.head(3).to_string(index=False))
    print("\n" + ("GAIA SMOKE TEST OK" if ok else "GAIA SMOKE TEST: PROBLEMS FOUND (see '!!' lines above)"))
    return 0 if ok else 1


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--smoke", action="store_true", help="check the service, table and column names")
    ap.add_argument("--smoke-gaia", action="store_true", help="check Gaia DR3 on Data Lab (used as a star-check fallback)")
    ap.add_argument("--at", nargs=2, type=float, metavar=("RA", "DEC"), help="look up one position")
    a = ap.parse_args()
    if a.smoke:
        sys.exit(smoke())
    if a.smoke_gaia:
        sys.exit(smoke_gaia())
    if a.at:
        info, status = tractor_reference([a.at[0]], [a.at[1]])
        print(status, info)
    else:
        ap.print_help()
