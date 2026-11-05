"""
tools/site_status.py — what the public site is actually showing, and how stale it is.

WHY THIS EXISTS (2026-11-05). The site read "Last run 28 Sep" for 38 days while
nothing anywhere failed loudly. Three layers broke in sequence and each one
looked healthy from where it sat:

  * Vercel kept serving the build of 29 Sep. Every page capped at
    `maxDuration = 60` regenerates only when Render answers inside 60 s, a
    spun-down free-tier Render takes ~82 s, and `/api/revalidate` - written on
    2026-08-19 for exactly this - was never called by any workflow. The page's
    own "stale Nd" marker is computed at RENDER time, so a page that never
    re-renders can never announce that it is stale.
  * From 22 Oct `ubuntu-latest` was Ubuntu 26.04, which has no CPython 3.12.0
    build, so every scheduled job died in `setup-python` in two seconds.
  * With no writes, Supabase paused the free project; the API then answered
    503 (correctly, and uncached), which the stale page hid.

So the alarm here reads what a VISITOR reads - the "Last run" stamp on the
home page - and, separately, what the API serves. A database-side check alone
would have passed for the first 23 days of the outage.

ONE RULE, from the silent-neutral landmines: a value that cannot be read is an
ALARM, never a pass. An unreachable API, a page with no parseable stamp, and a
calendar that does not cover today all fail the check.

Sessions are NSE sessions (`data.nse_calendar`), not calendar days, so a long
weekend or Diwali does not page anyone and a missed Friday is not forgiven by
the weekend after it.
"""

from __future__ import annotations

import re
import time
from dataclasses import dataclass, field
from datetime import date, datetime, timedelta, timezone

import pandas as pd

from data import nse_calendar

#: Render, which serves the API. Overridable by API_BASE_URL.
DEFAULT_API = "https://agentic-stock-forecast.onrender.com"

#: The alarm fires once this many NSE sessions have passed with nothing
#: published, counting only sessions strictly between the published run's date
#: and today (IST). Healthy at the 09:00 IST check: 0. ONE missed session has
#: three transient
#: precedents that each healed the next day (09-14 pooler auth timeout, 09-23
#: vendor window, 10-05 cancelled run), while TWO consecutive misses have no
#: transient precedent, and Supabase pauses a free project after ~7 idle days
#: (~5 sessions), so alerting at 2 leaves room to act before the second-order
#: failure lands.
MAX_MISSED_SESSIONS = 1

#: GitHub disables a public repository's scheduled workflows after 60 days with
#: no repository activity - which would silence this alarm along with
#: everything it watches. Warn this many days before that happens.
SCHEDULE_DISABLE_DAYS = 60
SCHEDULE_WARN_DAYS = 10

IST = timezone(timedelta(hours=5, minutes=30))

_MONTHS = {m: i for i, m in enumerate(
    ["Jan", "Feb", "Mar", "Apr", "May", "Jun",
     "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"], start=1)}

# The stamp `web/lib/format.ts::timestamp` renders: "28 Sep 2026, 20:53 IST",
# after "Last run" in the status line. Tags are stripped before matching.
_LAST_RUN = re.compile(r"Last run\s+(\d{1,2}) ([A-Z][a-z]{2}) (\d{4})")


class Unreadable(Exception):
    """A quantity the check needs could not be read. Always an alarm."""


def today_ist(now: datetime | None = None) -> date:
    return (now or datetime.now(timezone.utc)).astimezone(IST).date()


def visible_text(html: str) -> str:
    text = re.sub(r"<script.*?</script>", " ", html, flags=re.S)
    text = re.sub(r"<!--.*?-->", "", text, flags=re.S)
    text = re.sub(r"<[^>]+>", " ", text)
    return re.sub(r"\s+", " ", text)


def site_last_run(html: str) -> date:
    """The date in the page's "Last run" stamp. Raises `Unreadable` if absent -
    including the layout's "Pipeline status unavailable" fallback, which means
    the page rendered while the API was down."""
    match = _LAST_RUN.search(visible_text(html))
    if not match:
        if "Pipeline status unavailable" in visible_text(html):
            raise Unreadable("the site renders 'Pipeline status unavailable': "
                             "its last render could not read the API")
        raise Unreadable("no 'Last run' stamp on the page; the status line "
                         "changed shape or the page did not render")
    day, month, year = match.groups()
    if month not in _MONTHS:
        raise Unreadable(f"unrecognised month {month!r} in the 'Last run' stamp")
    return date(int(year), _MONTHS[month], int(day))


def api_last_run(payload: dict) -> date:
    """The run date the API reports (`MAX(last_updated)` over forecast_current)."""
    stamp = payload.get("last_updated")
    if not stamp or not payload.get("forecasts"):
        raise Unreadable("the API returned no forecasts or no last_updated")
    try:
        return pd.Timestamp(str(stamp)[:10]).date()
    except (ValueError, TypeError) as exc:
        raise Unreadable(f"unparseable last_updated {stamp!r}") from exc


def missed_sessions(published: date, today: date,
                    calendar: nse_calendar.NSECalendar | None = None) -> int:
    """NSE sessions strictly after `published` and strictly before `today`.

    Today is excluded because the check runs before the day's session closes;
    `published` is excluded because a run on session d publishes d. Raises
    `CalendarNotCurrent` when the calendar does not cover a date it needs,
    which the caller turns into an alarm rather than a guess.
    """
    calendar = calendar or nse_calendar.load()
    if published >= today:
        return 0
    days = pd.date_range(published + timedelta(days=1), today - timedelta(days=1))
    if len(days) == 0:
        return 0
    return int(calendar.session_mask(days).sum())


def schedule_days_left(pushed_at: str, today: date) -> int:
    """Days until GitHub's 60-day inactivity rule disables the schedules."""
    last = pd.Timestamp(pushed_at).date()
    return SCHEDULE_DISABLE_DAYS - (today - last).days


@dataclass
class Verdict:
    alarms: list[str] = field(default_factory=list)
    facts: list[str] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return not self.alarms

    def markdown(self, title: str) -> str:
        lines = [f"## {title}", ""]
        if self.alarms:
            lines += ["**ALARM**", ""] + [f"- {a}" for a in self.alarms] + [""]
        lines += ["What was read:", ""] + [f"- {f}" for f in self.facts]
        return "\n".join(lines) + "\n"


def judge(*, site_html: str | None, site_error: str | None,
          api_payload: dict | None, api_error: str | None,
          today: date, pushed_at: str | None = None,
          calendar: nse_calendar.NSECalendar | None = None,
          max_missed: int = MAX_MISSED_SESSIONS) -> Verdict:
    """Every input that could not be fetched or read is an alarm in its own
    right. The two layers are judged separately because they fail separately:
    for 23 days the API was current and the site was not."""
    v = Verdict()
    v.facts.append(f"today (IST): {today.isoformat()}; alarm when more than "
                   f"{max_missed} NSE session(s) have passed unpublished")

    layers = (("site", site_html, site_error, site_last_run),
              ("API", api_payload, api_error, api_last_run))
    for name, raw, error, read in layers:
        if raw is None:
            v.alarms.append(f"{name}: could not be fetched ({error})")
            continue
        try:
            published = read(raw)
        except Unreadable as exc:
            v.alarms.append(f"{name}: {exc}")
            continue
        try:
            missed = missed_sessions(published, today, calendar)
        except nse_calendar.CalendarNotCurrent as exc:
            v.alarms.append(f"{name}: staleness cannot be measured - {exc}")
            continue
        v.facts.append(f"{name}: last run {published.isoformat()}, "
                       f"{missed} NSE session(s) since without a publication")
        if missed > max_missed:
            v.alarms.append(f"{name}: last run {published.isoformat()} is "
                            f"{missed} NSE sessions old (threshold {max_missed})")

    if pushed_at:
        left = schedule_days_left(pushed_at, today)
        v.facts.append(f"last push {pushed_at[:10]}; GitHub disables the "
                       f"schedules in {left} day(s) without repository activity")
        if left <= SCHEDULE_WARN_DAYS:
            v.alarms.append(
                f"schedules: {left} day(s) until GitHub disables every scheduled "
                f"workflow in this repository, this alarm included. Push any commit.")
    return v


# ── fetching ─────────────────────────────────────────────────────────────────


def fetch(url: str, *, timeouts=(30, 90, 90), method: str = "GET",
          headers: dict | None = None, session=None):
    """GET/POST with a retry budget sized for Render's ~82 s cold start.

    Returns the final response, whatever its status; raises only when no
    response was obtained at all. A 5xx is retried, since the first request is
    the one that wakes a sleeping instance.
    """
    import requests
    session = session or requests
    last: Exception | None = None
    response = None
    for i, timeout in enumerate(timeouts):
        try:
            response = session.request(method, url, timeout=timeout,
                                        headers=headers or {})
            if response.status_code < 500:
                return response
        except Exception as exc:                                # noqa: BLE001
            last = exc
        if i < len(timeouts) - 1:
            time.sleep(5)
    if response is not None:
        return response
    raise ConnectionError(f"{method} {url}: no response ({last})")
