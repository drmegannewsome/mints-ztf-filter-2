# mints-ztf-filter-2
Filter ZTF candidates by user choices and visualize the output lightcurves and host systems for a shortlist of user-selected candidates

## How it fits together

* `.github/workflows/scan.yml` runs `ztf_filter_6000.py` every day and commits `docs/candidates.csv`.
* `docs/index.html` (GitHub Pages) is the single review page: it reads `candidates.csv`, lets you narrow the list live
  with the filter bar, shows the ALeRCE and Legacy Survey views for each target, and builds the follow-up list.
  (`docs/candidate_gui.html` only redirects to it.)
* Stage 6 of the scan checks each final candidate for an archival host spectrum with
  `spectra_finding/desi_agngal_crossmatch.py` and stores the result in the `spec_*` columns of `candidates.csv`.

## Archival-spectra check (Stage 6)

The check needs a local copy of the DESI DR1 AGN/Galaxy VAC (`agngal_desi.fits`, needs `pip install fitsio`).

* **GitHub Actions:** the workflow downloads it on the first run and caches it. Nothing to do.
* **Locally:** put the file at `spectra_finding/data/agngal_desi.fits` (git-ignored), or pass `--spec-vac PATH`,
  or set `DESI_AGNGAL_VAC`.
* If the file or `fitsio` is missing the scan still completes; `spec_checked` is `False` and the `spec_*` columns are blank.
* Note this is a match against the VAC, which is a subset of DESI DR1, so "no match" means "not in that catalog".
* `spec_agn` is `True` when a DESI match is a **QSO** (`SPECTYPE == QSO`, the Redrock fit) or has the VAC's own **AGN_ANY** bit
  (AGN_MASKBITS bit 0: any AGN diagnostic: QuasarNet, MgII, broad lines, BPT, WISE ...). `spec_agn_why` says which. Clean rows
  (ZWARN == 0) are used when there are any, otherwise all matches. `False` = checked, nothing AGN-like (or no DESI match). The GUI
  puts these objects in "In Likely AGN" alongside the Gaia AGN matches.

Useful flags: `--spec-radius ARCSEC` (default 2.0), `--no-spec-check`.

## Memory between runs (`state/scan_state.json`)

The scan remembers what it has decided, so each daily run only screens **new** objects:

| verdict | what happens next |
|---|---|
| not blue (or stopped being blue) | never re-screened |
| blue, but not within `--sigma-max` of its host | never re-screened (the sigma is stored, so changing `--sigma-max` later needs no new iinuclear run) |
| blue and nuclear (a tracked candidate) | only its photometry is refreshed each day (colour, rising, latest mag); nuclear, Gaia-AGN and spectrum results are reused. If it is no longer blue it is dropped |
| Gaia star | checked once (a star's Gaia verdict never changes); only new objects go to the X-Match each day |
| fewer than 4 g+r epochs | re-screened only once it has gained detections |
| no usable host for the nuclear test ("Host Unclear", below) | published as a candidate with a blank sigma, and tracked like any other candidate |

The workflow commits this file with `candidates.csv`. Records are dropped once an object is >100 days old.
`--reset-state` rebuilds from scratch, `--no-state` ignores it, and `--recheck-not-blue-days N` re-screens young "not blue"
objects that gain detections. If the settings that define a verdict change (blue threshold, epoch rules, `--no-forced`, or a new
`STATE_VERSION` after a code update), the old verdicts cannot be reused, so the run starts a new state file and saves into it as it
goes. (Until 2026-11-30 the file was instead ignored and never overwritten until someone passed `--reset-state`; with a code update
that meant every nightly run was a cold start whose progress was thrown away.)

**A short window never shrinks the list.** `--days` only sets how far back *new* objects are looked for. Every tracked candidate
younger than 90 days (`MAX_AGE_DAYS`) stays in `candidates.csv` however narrow the run, and gets its photometry refreshed like the
rest (one ALeRCE photometry pull each; no nuclear / Gaia-AGN / spectrum work is repeated). So a quick `days = 14` run with
`recheck_stars` re-checks **every** published candidate, not only the young ones, and a candidate that has stopped being blue or has
been caught as a star still leaves the list. The log line is `Carry : N tracked candidates found by earlier scans ...`.

**The stamp remembers the widest scan.** The state file keeps how far the widest-window scan got. A narrower run adds one line to
`last_run.txt`, e.g. `WIDEST SCAN (90 d, 2026-11-29): 6,712 of 16,410 objects not yet screened` (or `all N objects screened`), so
the review page still shows how complete the wide net is.

## What a candidate must satisfy

* **Epochs:** at least **3** matched epochs. An epoch is a g night and an r night (nights = detections less than 0.5 d apart,
  per band) taken within **1.5 days** of each other; the i band is never used. `ndet` / `--min-ndet` is only a coarse pre-filter and
  counts alerts in every band, so it says nothing about g/r. The g/r points can be alerts or forced photometry (S/N > ~3.6);
  `candidates.csv` has `n_alert_g`, `n_alert_r`, `n_alert_i` and `n_forced_gr` so you can see which.
* **Positive differences only:** a g/r point counts only if the source is *brighter* than the reference image (`isdiffpos` = +1, alerts and
  forced photometry alike). A negative difference is a subtraction residual or a variable star dipping below its reference, not a transient
  rising (ZTF22abieeab had five negative i-band alerts and g/r "detections" that were all negative residuals at 16 mag). `n_negative_gr` in the CSV
  counts what was dropped; `REQUIRE_POSITIVE_DIFF` in the script turns the rule off.
* **Blue:** the latest 3 matched epochs have a weighted g-r < -0.05.
* **Nuclear:** only `nuclear_sigma <= --sigma-max`, default **2.4477**, which is iinuclear's own p > 0.05. `nuclear_sigma` is
  sqrt(chi2) of the 2-D offset between the mean ZTF position and the host, so p = exp(-sigma^2/2): sigma 1 = p 0.61, 2 = 0.135,
  2.45 = 0.05, 3 = 0.011. There is no separate p-value cut; `is_nuclear` / `nuclear_pvalue` are iinuclear's p > 0.05 flag and the
  p-value (a row kept with `--sigma-max 3` can show `is_nuclear = False`).
* **Not a star** (Gaia, below) and not a CV/Nova. Spectra, Gaia-AGN, host type: informational only.
* **Not a classified supernova on TNS** (last step, "Stage 4c", below).
* **Host Unclear:** an object with no usable host in any reference is *not* dropped. It is kept as a candidate with `host_unclear = True`,
  a blank `nuclear_sigma` and the reason in `host_note`, goes through the Gaia, AGN and spectrum stages like the rest, and the GUI lists it in
  its own "Host Unclear" bin below "In Likely AGN" (an object that is host-unclear and also AGN-matched stays in Host Unclear; its AGN badge
  still shows). A host reference counts as unusable when its centre is **more than 5" from the ZTF position and its error is 3" or more**
  (`HOST_UNCLEAR_SEP_ARCSEC`, `HOST_UNCLEAR_ERR_ARCSEC`); both conditions are needed. An unusable reference falls through to the next one
  (LS, PS1, SDSS). Such a reference is almost never the transient's host, and with a large error it passes any sigma test.
  The GUI sigma filter never hides a Host Unclear row (it has no sigma).

**Re-checking stars on candidates that are already published** (`--recheck-stars`, off by default): re-runs the one-by-one Gaia
archive check on every candidate about to be published, ignoring the cached verdicts, and prints one line per candidate
(`STAR` / `not a star`, the Gaia source's separation, G, pm and parallax significance, or "no Gaia source within 2"").
The per-object Gaia archive calls share 3 slots and make 2 attempts (rate-limit responses wait 5x longer between them) (the archive allows 5 parallel jobs per user and rejects beyond its queue). Newly rejected objects are banked as stars and never come back. Nothing else is re-screened. A bulk X-Match request of 100+ objects
that returns no rows at all is now treated as a failed request (retried later) rather than "no star here".

**When the Gaia archive is down.** Two different Gaia services are used. The bulk star check in Stage 1b goes through CDS X-Match
(VizieR, independent of ESA). The per-object fallback (Stage 4b, `--recheck-stars`) and the Gaia-AGN annotation (Stage 5) use the ESA
Gaia Science Archive. If the archive answers "down for maintenance" (as it does during DR4 preparations), or 3 calls in a row fail on
every attempt, the scan stops calling it for that run (one log line instead of one HTML error page per object) and those
candidates are published unchecked (`is_star` blank, `gaia_agn` blank; the GUI shows a "Gaia unchecked" badge). They are checked on
the first run after the archive is back; nothing needs resetting. Stage 1b now also logs how many of the objects it X-matched have a
Gaia source within 2".

**The ESA archive can also answer wrongly instead of failing** (an empty table, which looks exactly like "no Gaia source
here"): in Nov 2026, 175 of 183 candidates had `is_star = False` with no proper motion or parallax, which is what that looks like.
So before any per-object ESA query, the scan runs a **self-test**: one cone search on a dense Galactic-bulge field, which must return
sources. If it fails, ESA answers are not trusted for the run: the star check goes to **Gaia DR3 on NOIRLab Data Lab**
(`gaia_dr3.gaia_source`, same rule: pm or parallax > 5 sigma, or a G <= 19 source within 1"; needs `ls_reference.py`, so commit it)
and the Gaia-AGN query is skipped. The self-test is repeated after the batch, and if it fails then, ESA's "no match" answers from that batch
are discarded rather than banked. If Data Lab fails too (5 failures in a row) the candidates stay unchecked. The CSV column `gaia_via` says
which service answered (`esa` / `datalab`). `python ls_reference.py --smoke-gaia` tests the Data Lab route; `python inspect_object.py <ZTF name>`
shows the self-test and both routes for one object. Verdicts banked wrongly before this change are repaired by one `recheck_stars` run.

**Star / variable flags (no catalogue needed).** `likely_star` and `star_flags` in the CSV, computed from numbers the scan already has:

| code | meaning | default cut |
|---|---|---|
| `neg:N` | N significant *negative* g/r differences (alerts, and forced points with e_mag <= 0.3; noise-level forced points are not counted): the source is fainter than the reference about as often as brighter, as a variable star is. A transient on a galaxy only adds flux. | N >= 3 (`STAR_NEG_MIN`) **and** N / (N + significant positive points) >= 0.15 (`STAR_NEG_FRAC`); `n_positive_gr` is in the CSV |
| `bright:M` | latest difference magnitude brighter than any nuclear transient | m < 15 (`STAR_BRIGHT_MAG`) |
| `colour:C` | g-r bluer than thermal emission allows (bright enough for a small error) | g-r < -1.0 and m < 19 |
| `old:YYYY` | the ZTF name is from an earlier year than `firstmjd`. **Off by default** (`STAR_OLD_NAME = False`): an old name alone, often one spurious early alert, never moves a currently flaring object out of the main list | off |

Nothing is removed from the CSV. The review page lists flagged objects in a last bin, **Likely Stellar / Variable**, with the reasons
on each row and in a tooltip, unless the object has an AGN match (Gaia or DESI), in which case it stays in "In Likely AGN" with a
"star flags" badge (a real AGN flare can be an old object). On the 2026-11-30 scan (183 rows), 0 of the 35 AGN-matched candidates had
3+ negative differences and 64 of the other 148 did. `ps1_sgscore` / `ps1_dist` (the PS1 star/galaxy score and distance that the
alert stream attaches; 0 = galaxy, 1 = star) are recorded for information only and are not used in any cut yet.

## Known supernovae: the TNS check (`tns_check.py`)

The last elimination step runs only on the candidates that survived everything else (a day's worth, once the 90-day backlog is done):
any candidate that the Transient Name Server lists with a **classification containing "SN"** (SN Ia, SN IIn, SN Ic-BL, ... and also
SLSN-I / SLSN-II, which contain it) is removed. TDE, AGN, Nova, CV, LBV, FBOT, "Other" and unclassified AT objects are never removed. Matching is by ZTF
name (it appears among the TNS object's internal names) or by position within 3" (`MATCH_ARCSEC`), **and** the TNS object must have been discovered no more than 100 days
before the candidate's first detection (`MAX_PRIOR_DAYS`; `None` switches it off). That guard is there so that an old supernova
at the same nucleus does not remove a new flare there. Removed objects are banked in the state file as `sn` (later runs skip them
without asking TNS) and listed, with the TNS name, type and how they matched, in **`docs/tns_removed.csv`** so you can audit them.

It uses the daily public TNS object list (one download per run, matched locally), and falls back to a few throttled API cone searches
if the download fails. It needs a TNS *bot*: create one on wis-tns.org, then add three GitHub Actions secrets,
`TNS_API_KEY`, `TNS_BOT_ID`, `TNS_BOT_NAME` (the workflow passes them to the scan). **It never removes anything on a failure**:
no credentials, no network, or a changed file format leave every candidate in, and `docs/last_run.txt` says `TNS CHECK SKIPPED` /
`FAILED`. `python tns_check.py --smoke` (with the three variables set locally) tests the download and parsing;
`python tns_check.py --at RA DEC` checks one position; `--no-tns` switches the step off for a run.

## Review page filters

* **Window for latest data points (days):** keeps objects whose most recent ZTF g/r detection (`last_mjd` in the CSV: the newest alert or
  significant forced point the scan kept, positive differences only) is within this many days of *today*, whatever the discovery date. The scan
  itself is unchanged: it still looks back as far as its `--days`. A row with no `last_mjd` (an older CSV, or a last-known row) is never hidden by it.
  Default 30.
* **Nuclear tolerance:** defaults to 2.4477, the scan's own cut. The GUI can only tighten what the scan kept.

## Time budget and the default 90-day window

The workflow scans the last **90 days** (`--days 90`). `--max-minutes 200` (job limit 240) is there for the first, cold-start run:
newest objects are screened first; when the time is up the scan **saves its progress**, publishes what it has, and
`docs/last_run.txt` says `PARTIAL SCAN`. The next run continues with only the objects not yet decided.

Every stage logs a minute-stamped line, and a watchdog (budget + 25 min) prints every thread's stack and exits non-zero if
anything is still running, so a stall shows up in the log instead of as a silent 4-hour cancellation. The state file is
committed even then.

**If the CDS X-Match service is down** (as it was in Nov 2026): the first failed request trips a circuit breaker and the bulk
star check is skipped for that run (it costs about a minute, not hours). Objects that become candidates are then star-checked one by
one against the Gaia archive ("Stage 4b"), and objects not yet checked are retried in bulk on later runs. Nothing needs changing when
CDS comes back.

**Service errors are never turned into verdicts.** iinuclear hides its own network failures, so a PanSTARRS or ALeRCE outage used to
look like "no host". The scan now tells the two apart: a real "no PS1/SDSS host" is recorded (and retried up to 3 times), while a failed
lookup is retried in place, left undecided, and stops the nuclear stage if 20 in a row fail. ALeRCE 429s slow every thread down together
and the pace recovers on its own.

**No second ALeRCE fetch for the nuclear test.** iinuclear's `get_data()` re-downloads each object's detections from ALeRCE, which Stage 2
already has. The scan passes those positions in, so the nuclear stage makes no ALeRCE calls. The sigma is still computed with iinuclear's own
`get_galaxy_center` and `check_nuclear`; only the host reference and its error are chosen here.

**Host reference: Legacy Survey, then PS1, then SDSS.** For each object the first reference that has a host within 3" is used:
1. Legacy Survey DR10 Tractor (NOIRLab Data Lab, plain `requests`, anonymous token; no `astro-datalab` install needed, and please do not install it,
   it pins old numpy/pandas/astropy). Error = sqrt(formal Tractor error^2 + 0.2"^2); the floor dominates.
2. PS1 DR2 (MAST), with iinuclear's own error model. Legacy Survey does not cover the Galactic plane, so low-|b| objects land here.
3. SDSS DR18 (SkyServer) as a last resort. SkyServer has been returning HTTP 403 pages intermittently, which iinuclear reports as a header-column error.
A reference whose centre is >5" away with an error >=3" is skipped too (see Host Unclear). A reference that errors is skipped and recorded; if nothing has a host and any reference errored, the object is a service error (retried later, not
cached as "no host"). Only when every reference answered and none has a host is it "no host". `nuclear_ref` and `host_type` (Tractor morphology, e.g.
PSF/REX/SER) are saved per object and in the CSV. `--no-legacy-survey` restores the PS1-then-SDSS behaviour.
The state version is now 4 (host-unclear records carry their full row): the first run after the update starts a new state file by itself. A Gaia query that still fails after its 2 attempts leaves the object in (kept and retried next run, never banked as "not a star").

`python ls_reference.py --smoke` checks the service and column names; `python ls_reference.py --at RA DEC` diagnoses one position;
`python compare_references.py --from-state state/scan_state.json [--status nohost]` compares the old and Tractor references on the same detections.

**Runs never overlap or go stale.** Scans share one queue (`concurrency`), each checks out the latest commit when it starts, a daily
run that GitHub starts less than 10 h after another scan is skipped, results are also saved as a workflow artifact (14 days), and the
push prefers the new results if the branch moved. Nothing re-triggers a scan automatically: the only triggers are the daily cron and the
manual button (GitHub often starts the cron run hours late).

Rough cost of a cold start over 90 days (~17,000 objects): ALeRCE photometry runs at ~150 objects/min with `--rate 5`, i.e. about
2 hours; iinuclear is quick (~200 blue objects in under 2 minutes). Once the state file is full, a daily run only handles the ~200 new
objects plus the tracked candidates.

Quick local test of one object (incl. the DESI check): `python ztf_filter_6000.py --target ZTF26abyczrf --spec-vac PATH/agngal_desi.fits`

## Looking at one object (`inspect_object.py`)

`python inspect_object.py ZTF22abieeab` prints what the scan sees for that object: the ALeRCE object-table row (name year vs
`firstmjd`), the raw band codes and counts in the alert detections and in the forced photometry, the g/r nights and matched
epochs that result, the Gaia star check (2" cone, a dense-field sanity cone, and the nearest sources out to 6"), the Legacy Survey sources (DR10 and DR9), and the host reference and nuclear sigma exactly as the scan computes them. Use it when a
candidate looks wrong (star, i-band-only data).
