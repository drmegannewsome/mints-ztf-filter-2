"""Transient Name Server (TNS) check: which candidates are already classified as supernovae?

Used by ztf_filter_6000.py as its last elimination step. Nothing here is imported unless the scan runs it, and every
failure ends as "could not check" -- a candidate is only ever removed on a positive match, never because TNS was
unreachable.

CREDENTIALS (a TNS *bot*; https://www.wis-tns.org -> your account -> Bots): three environment variables
    TNS_API_KEY   the bot's API key
    TNS_BOT_ID    the bot's numeric id
    TNS_BOT_NAME  the bot's name
For GitHub Actions put the three in the repository's Settings -> Secrets and variables -> Actions.

HOW IT CHECKS (preferred route): TNS publishes its whole public object list as one file, refreshed daily
(tns_public_objects.csv.zip). One download per run is cross-matched locally -- no per-object requests, which TNS rate-limits
(cone searches most strictly). Only rows whose TNS `type` contains "SN" matter. A candidate is matched
  * by name:     its ZTF name is among the object's TNS internal names, or
  * by position: within MATCH_ARCSEC of the object's TNS position,
and in both cases only if the TNS object was discovered no earlier than MAX_PRIOR_DAYS before the candidate's first
detection (an old SN at the same nucleus is not this flare; set MAX_PRIOR_DAYS = None to switch that guard off).
FALLBACK: if the file cannot be fetched, a few throttled TNS API cone searches (classified objects only).

Run `python tns_check.py --smoke` once with your credentials set to see that the download and parsing work, and
`python tns_check.py --at RA DEC [--oid ZTF26abc] [--first-mjd 61300]` to test one position.
"""
import io
import os
import sys
import json
import time
import zipfile
import argparse
import numpy as np
import pandas as pd

PUBLIC_CSV_URL = "https://www.wis-tns.org/system/files/tns_public_objects/tns_public_objects.csv.zip"
API_SEARCH_URL = "https://www.wis-tns.org/api/get/search"
API_OBJECT_URL = "https://www.wis-tns.org/api/get/object"

REMOVE_SUBSTRING = "SN"        # a TNS classification containing this is removed (SN Ia, SN IIn, SN Ic-BL, SLSN-I, ...)
MATCH_ARCSEC = 3.0             # position match radius
MAX_PRIOR_DAYS = 100.0         # the TNS discovery may precede the candidate's first detection by at most this; None = no guard
API_MAX_CALLS = 60             # fallback only: hard cap on TNS API requests per run
API_MIN_INTERVAL_S = 7.0       # fallback only: spacing between requests (TNS limits per 60 s window; cone searches strictest)
HTTP_TIMEOUT = 180
_WANT = ("objid", "name_prefix", "name", "ra", "declination", "type", "internal_names", "discoverydate")


def credentials():
    """(api_key, bot_id, bot_name) from the environment, or None if any is missing."""
    key, bid, name = (os.environ.get(k, "").strip() for k in ("TNS_API_KEY", "TNS_BOT_ID", "TNS_BOT_NAME"))
    return (key, bid, name) if (key and bid and name) else None


def _headers(creds):
    _key, bid, name = creds
    return {"User-Agent": 'tns_marker' + json.dumps({"tns_id": int(bid), "type": "bot", "name": name})}


# --------------------------------------------------------------------------- #
#  Preferred route: the daily public-objects file
# --------------------------------------------------------------------------- #
def parse_public_csv(raw):
    """DataFrame (lower-case columns, strings) from the bytes of tns_public_objects.csv.zip, or of the bare csv."""
    if raw[:2] == b"PK":
        zf = zipfile.ZipFile(io.BytesIO(raw))
        raw = zf.read(zf.namelist()[0])
    text = raw.decode("utf-8", "replace")
    if "\n" in text and not ("name_prefix" in text.split("\n", 1)[0].lower() or "objid" in text.split("\n", 1)[0].lower()):
        text = text.split("\n", 1)[1]                                   # the file starts with a timestamp line
    df = pd.read_csv(io.StringIO(text), dtype=str, keep_default_na=False)
    df.columns = [c.strip().lower() for c in df.columns]
    missing = [c for c in ("name", "ra", "declination", "type") if c not in df.columns]
    if missing:
        raise RuntimeError(f"TNS public-objects file has no column(s) {missing}; found {list(df.columns)[:12]}")
    return df[[c for c in _WANT if c in df.columns]]


def download_public_objects(creds, timeout=HTTP_TIMEOUT):
    import requests
    r = requests.post(PUBLIC_CSV_URL, headers=_headers(creds), data={"api_key": creds[0]}, timeout=timeout)
    if r.status_code != 200:
        raise RuntimeError(f"TNS public-objects download: HTTP {r.status_code}: {r.text[:200].strip()}")
    if r.content[:2] != b"PK" and b"name_prefix" not in r.content[:2000]:
        raise RuntimeError(f"TNS public-objects download is not a csv/zip: {r.text[:200].strip()!r}")
    return parse_public_csv(r.content)


def _to_deg(col, hours):
    """Decimal degrees from a column that holds either decimal degrees or sexagesimal strings."""
    num = pd.to_numeric(col, errors="coerce")
    if num.notna().mean() > 0.9:
        return num.to_numpy(float)
    from astropy.coordinates import Angle
    import astropy.units as u
    out = np.full(len(col), np.nan)
    for i, v in enumerate(col):
        try:
            out[i] = Angle(str(v), unit=(u.hourangle if hours else u.deg)).deg
        except Exception:
            pass
    return out


def _mjd(datestr):
    t = pd.to_datetime(pd.Series(datestr), errors="coerce", utc=True)
    return ((t - pd.Timestamp("1970-01-01", tz="UTC")).dt.total_seconds() / 86400.0 + 40587.0).to_numpy(float)


def classified(df, substring=REMOVE_SUBSTRING):
    """Rows whose TNS type contains `substring` (case-sensitive: 'SN Ia', 'SN IIn', 'SLSN-I', ...), with the columns the
    matcher needs: tns_name, tns_type, ra_deg, dec_deg, disc_mjd, tokens (set of upper-cased internal names)."""
    d = df[df["type"].str.contains(substring, regex=False)].copy()
    d["tns_type"] = d["type"].str.strip()
    prefix = d["name_prefix"].astype(str).str.strip() if "name_prefix" in d.columns else ""
    d["tns_name"] = (prefix + " " + d["name"].astype(str).str.strip()).str.strip()
    d["ra_deg"] = _to_deg(d["ra"], hours=True)
    d["dec_deg"] = _to_deg(d["declination"], hours=False)
    d["disc_mjd"] = _mjd(d["discoverydate"]) if "discoverydate" in d.columns else np.nan
    names = d["internal_names"] if "internal_names" in d.columns else pd.Series([""] * len(d), index=d.index)
    d["tokens"] = [{t.strip().upper() for t in str(v).split(",") if t.strip()} for v in names]
    return d.reset_index(drop=True)


def match_candidates(cands, sn, radius_arcsec=MATCH_ARCSEC, max_prior_days=MAX_PRIOR_DAYS):
    """cands: list of dicts with oid, ra, dec, firstmjd. sn: output of classified(). Returns {oid: hit} where
    hit = {"tns_name", "tns_type", "sep_arcsec" (None for a name match), "by" ("name"/"position"), "disc_mjd"}."""
    from astropy.coordinates import SkyCoord
    import astropy.units as u
    hits = {}
    if not len(sn) or not cands:
        return hits

    def recent_enough(first_mjd, disc):
        if max_prior_days is None or not np.isfinite(disc) or first_mjd is None or not np.isfinite(first_mjd):
            return True                                                 # nothing to compare: do not exempt it
        return disc >= first_mjd - max_prior_days

    by_token = {}
    for i, toks in enumerate(sn["tokens"]):
        for t in toks:
            by_token.setdefault(t, []).append(i)
    ok = np.isfinite(sn["ra_deg"].to_numpy()) & np.isfinite(sn["dec_deg"].to_numpy())
    idx = np.flatnonzero(ok)
    sc = SkyCoord(sn["ra_deg"].to_numpy()[idx] * u.deg, sn["dec_deg"].to_numpy()[idx] * u.deg) if len(idx) else None
    for c in cands:
        fm = c.get("firstmjd")
        fm = float(fm) if fm is not None else np.nan
        best = None
        for i in by_token.get(str(c["oid"]).upper(), []):
            if recent_enough(fm, sn["disc_mjd"][i]):
                best = (i, None, "name")
                break
        ra, dec = c.get("ra"), c.get("dec")
        if best is None and sc is not None and ra is not None and dec is not None and np.isfinite(ra) and np.isfinite(dec):
            sep = SkyCoord(float(ra) * u.deg, float(dec) * u.deg).separation(sc).arcsec
            for k in np.argsort(sep):
                if sep[k] > radius_arcsec:
                    break
                i = int(idx[k])
                if recent_enough(fm, sn["disc_mjd"][i]):
                    best = (i, float(sep[k]), "position")
                    break
        if best is not None:
            i, sep, how = best
            hits[c["oid"]] = {"tns_name": sn["tns_name"][i], "tns_type": sn["tns_type"][i], "sep_arcsec": sep,
                              "by": how, "disc_mjd": float(sn["disc_mjd"][i]) if np.isfinite(sn["disc_mjd"][i]) else None}
    return hits


# --------------------------------------------------------------------------- #
#  Fallback: throttled API cone searches
# --------------------------------------------------------------------------- #
def _api_post(url, creds, payload, timeout=60):
    import requests
    r = requests.post(url, headers=_headers(creds), data={"api_key": creds[0], "data": json.dumps(payload)}, timeout=timeout)
    if r.status_code == 429:
        raise RuntimeError("TNS rate limit (HTTP 429)")
    if r.status_code != 200:
        raise RuntimeError(f"TNS API HTTP {r.status_code}: {r.text[:200].strip()}")
    return r.json()


def api_check(cands, creds, radius_arcsec=MATCH_ARCSEC, max_calls=API_MAX_CALLS, substring=REMOVE_SUBSTRING,
              max_prior_days=MAX_PRIOR_DAYS):
    """Cone search each candidate (classified objects only), then read the object type. Stops at the first rate-limit
    answer or after max_calls requests. Returns (hits, n_unchecked)."""
    hits, calls, done = {}, 0, 0
    for c in cands:
        if calls >= max_calls - 1:
            break
        try:
            time.sleep(API_MIN_INTERVAL_S)
            rep = _api_post(API_SEARCH_URL, creds, {"ra": f"{float(c['ra']):.6f}", "dec": f"{float(c['dec']):.6f}",
                                                    "radius": str(radius_arcsec), "units": "arcsec", "classified_sne": "1"})
            calls += 1
            for o in (rep.get("data", {}).get("reply") or []):
                time.sleep(API_MIN_INTERVAL_S)
                full = _api_post(API_OBJECT_URL, creds, {"objname": o["objname"], "objid": "", "photometry": "0", "spectra": "0"})
                calls += 1
                d = full.get("data", {}).get("reply") or {}
                typ = ((d.get("object_type") or {}).get("name") or "").strip()
                disc = _mjd([d.get("discoverydate", "")])[0]
                fm = c.get("firstmjd")
                if substring in typ and (max_prior_days is None or not np.isfinite(disc) or fm is None
                                         or disc >= float(fm) - max_prior_days):
                    hits[c["oid"]] = {"tns_name": f"{o.get('prefix', '')} {o['objname']}".strip(), "tns_type": typ,
                                      "sep_arcsec": None, "by": "position", "disc_mjd": float(disc) if np.isfinite(disc) else None}
                    break
            done += 1
        except RuntimeError as exc:
            print(f"    [TNS API: {exc}; stopping the fallback]")
            break
        except Exception as exc:
            print(f"    [TNS API call failed for {c['oid']}: {type(exc).__name__}: {str(exc)[:120]}]")
    return hits, len(cands) - done


# --------------------------------------------------------------------------- #
def check(cands, creds=None):
    """cands: list of dicts (oid, ra, dec, firstmjd). Returns (hits, status, n_unchecked):
    status "ok:file" / "ok:api" / "no_credentials" / "failed: <why>"; hits as in match_candidates()."""
    creds = creds or credentials()
    if creds is None:
        return {}, "no_credentials", len(cands)
    if not cands:
        return {}, "ok:file", 0
    why = ""
    for attempt in range(2):
        try:
            sn = classified(download_public_objects(creds))
            return match_candidates(cands, sn), f"ok:file ({len(sn)} classified SN rows in the TNS list)", 0
        except Exception as exc:
            why = f"{type(exc).__name__}: {str(exc)[:200]}"
            time.sleep(5)
    try:
        hits, left = api_check(cands, creds)
        if left < len(cands):
            return hits, f"ok:api (file download failed: {why})", left
    except Exception as exc:
        why += f"; API fallback: {type(exc).__name__}: {str(exc)[:120]}"
    return {}, f"failed: {why}", len(cands)


def _smoke():
    creds = credentials()
    if creds is None:
        print("Set TNS_API_KEY, TNS_BOT_ID and TNS_BOT_NAME first (see the top of this file).")
        return 1
    t0 = time.time()
    try:
        df = download_public_objects(creds)
    except Exception as exc:
        print(f"!! download failed: {exc}")
        return 1
    sn = classified(df)
    print(f"downloaded {len(df):,} TNS objects in {time.time() - t0:.0f} s; columns {list(df.columns)}")
    print(f"types containing {REMOVE_SUBSTRING!r}: {len(sn):,} objects; most common types:")
    print(sn["tns_type"].value_counts().head(12).to_string())
    print("types NOT containing it (so never removed), most common:")
    print(df[~df["type"].str.contains(REMOVE_SUBSTRING, regex=False)]["type"].replace("", "(unclassified)").value_counts().head(12).to_string())
    bad = int((~np.isfinite(sn["ra_deg"])).sum())
    print(f"positions parsed: {len(sn) - bad:,} ok, {bad} unparsable; discovery dates parsed: {int(np.isfinite(sn['disc_mjd']).sum()):,}")
    if len(sn):
        r = sn.iloc[len(sn) // 2]
        hit = match_candidates([{"oid": "ZTF-test", "ra": r.ra_deg + 0.5 / 3600, "dec": r.dec_deg, "firstmjd": r.disc_mjd}], sn)
        print("self-check (a point 0.5\" from one SN row):", hit)
        ok = "ZTF-test" in hit
        print("\nTNS SMOKE TEST " + ("OK" if ok else "FAILED: the match did not find the SN"))
        return 0 if ok else 1
    return 1


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--smoke", action="store_true", help="download the public list and test parsing + matching")
    ap.add_argument("--at", nargs=2, type=float, metavar=("RA", "DEC"), help="check one position (degrees)")
    ap.add_argument("--oid", default="ZTF-test")
    ap.add_argument("--first-mjd", type=float, default=None, help="candidate first detection (for the discovery-date guard)")
    a = ap.parse_args()
    if a.smoke:
        sys.exit(_smoke())
    if a.at:
        h, st, _n = check([{"oid": a.oid, "ra": a.at[0], "dec": a.at[1], "firstmjd": a.first_mjd}])
        print(st); print(h or "no classified SN match")
        sys.exit(0)
    ap.print_help()
