"""
The site staleness alarm and the publish step (2026-11-05).

The public site read "Last run 28 Sep" for 38 days with nothing failing loudly:
Vercel served the 29 Sep build (no workflow ever called /api/revalidate, and a
60 s page cap cannot outlast Render's ~82 s cold start), the daily job died in
setup-python from 22 Oct (ubuntu-latest -> 26.04, no CPython 3.12.0), and
Supabase then paused. These tests pin:

  * the alarm fires exactly when the threshold is crossed, in NSE sessions;
  * it reproduces the outage on both layers, including the 23 days when the
    API was current and only the SITE was stale - the case a database check
    misses;
  * anything it cannot read is an alarm, never a pass;
  * the publish step only reports success once the page shows the new run;
  * no workflow runs on a floating runner label again.
"""

from __future__ import annotations

from datetime import date
from pathlib import Path

import pytest
import yaml

from data import nse_calendar
from tools import publish_site, site_status
from tools.site_status import Unreadable, judge, missed_sessions

ROOT = Path(__file__).resolve().parent.parent

# The status line exactly as Vercel served it on 2026-11-05.
LIVE_FRAGMENT = ('<span>Last run<!-- --> <span class="text-mid">28 Sep 2026, '
                 '20:53 IST</span></span><span aria-hidden="true">/</span>')


def page(day: str) -> str:
    """A minimal page carrying the status line for `day` (YYYY-MM-DD)."""
    d = date.fromisoformat(day)
    return (f'<html><body><span>Last run<!-- --> <span class="text-mid">'
            f'{d.day} {d.strftime("%b")} {d.year}, 20:53 IST</span></span>'
            f'</body></html>')


def api(day: str) -> dict:
    return {"forecasts": [{"ticker": "TCS.NS"}], "total": 1,
            "last_updated": f"{day}T20:53:06.123"}


def verdict(site_day=None, api_day=None, today="2026-11-05", **kw):
    return judge(site_html=page(site_day) if site_day else None,
                 site_error=None if site_day else "unreachable",
                 api_payload=api(api_day) if api_day else None,
                 api_error=None if api_day else "HTTP 503",
                 today=date.fromisoformat(today), **kw)


# ── reading what the visitor reads ────────────────────────────────────────────


def test_the_stamp_is_read_from_the_page_as_vercel_serves_it():
    assert site_status.site_last_run(LIVE_FRAGMENT) == date(2026, 9, 28)


def test_the_pipeline_unavailable_fallback_is_unreadable_not_fresh():
    html = "<span>Pipeline status unavailable</span>"
    with pytest.raises(Unreadable, match="could not read the API"):
        site_status.site_last_run(html)


def test_a_page_without_a_stamp_is_unreadable():
    with pytest.raises(Unreadable, match="no 'Last run' stamp"):
        site_status.site_last_run("<html><body>Forecasts</body></html>")


def test_an_api_with_no_forecasts_is_unreadable():
    with pytest.raises(Unreadable):
        site_status.api_last_run({"forecasts": [], "last_updated": "2026-11-04"})


# ── counting in NSE sessions ─────────────────────────────────────────────────


def test_a_weekend_costs_no_sessions():
    # Friday's run read on Monday morning: nothing has been missed.
    assert missed_sessions(date(2026, 10, 30), date(2026, 11, 2)) == 0


def test_an_nse_holiday_costs_no_sessions():
    cal = nse_calendar.load()
    assert not cal.is_session(date(2026, 11, 10))          # pinned by the file
    assert missed_sessions(date(2026, 11, 9), date(2026, 11, 11)) == 0


def test_the_outage_counts_every_session_it_hid():
    # Last successful run 21 Oct; checked 5 Nov. 22-23, 26-30 Oct, 2-4 Nov.
    assert missed_sessions(date(2026, 10, 21), date(2026, 11, 5)) == 10


# ── the threshold ────────────────────────────────────────────────────────────


def test_one_missed_session_is_tolerated():
    # Tuesday's check after Friday's run: only Monday was missed.
    v = verdict("2026-10-30", "2026-10-30", today="2026-11-03")
    assert v.ok, v.alarms


def test_the_alarm_fires_once_the_threshold_is_crossed():
    # Wednesday's check after Friday's run: Monday AND Tuesday were missed.
    v = verdict("2026-10-30", "2026-10-30", today="2026-11-04")
    assert not v.ok
    assert any("2 NSE sessions old" in a for a in v.alarms), v.alarms


def test_a_current_site_and_api_pass():
    assert verdict("2026-11-04", "2026-11-04", today="2026-11-05").ok


# ── the outage, reproduced ───────────────────────────────────────────────────


def test_the_site_alone_was_stale_and_the_alarm_sees_it():
    # 20 Oct 2026: the API served the 19 Oct run; the site showed 28 Sep.
    v = verdict("2026-09-28", "2026-10-19", today="2026-10-20")
    assert [a for a in v.alarms if a.startswith("site")]
    assert not [a for a in v.alarms if a.startswith("API")]


def test_today_both_layers_alarm():
    v = judge(site_html=LIVE_FRAGMENT, site_error=None, api_payload=None,
              api_error="HTTP 503: The forecast database is unavailable",
              today=date(2026, 11, 5))
    assert any(a.startswith("site:") for a in v.alarms)
    assert any(a.startswith("API:") and "503" in a for a in v.alarms)


def test_a_calendar_that_does_not_cover_today_is_an_alarm_not_a_guess():
    cal = nse_calendar.NSECalendar(frozenset(), frozenset(), frozenset({2026}))
    v = verdict("2026-12-31", "2026-12-31", today="2027-01-06", calendar=cal)
    assert not v.ok
    assert all("cannot be measured" in a for a in v.alarms), v.alarms


def test_the_sixty_day_schedule_rule_warns_before_it_bites():
    # Last push 29 Sep: GitHub would have disabled every schedule on 28 Nov.
    v = verdict("2026-11-24", "2026-11-24", today="2026-11-25",
                pushed_at="2026-09-29T18:14:52Z")
    assert any("Push any commit" in a for a in v.alarms), v.alarms
    fine = verdict("2026-11-24", "2026-11-24", today="2026-11-25",
                   pushed_at="2026-11-06T10:00:00Z")
    assert fine.ok, fine.alarms


# ── the CLI ──────────────────────────────────────────────────────────────────


class _Resp:
    def __init__(self, status, text="", payload=None):
        self.status_code, self.text, self._payload = status, text, payload

    def json(self):
        return self._payload


def test_the_cli_exits_nonzero_on_an_alarm_and_writes_the_report(monkeypatch, tmp_path):
    from tools import check_site_staleness as cli
    monkeypatch.setattr(site_status, "today_ist", lambda: date(2026, 11, 5))
    monkeypatch.setattr(site_status, "fetch", lambda url, **kw:
                        _Resp(200, LIVE_FRAGMENT) if "/api/" not in url
                        else _Resp(503, "database unavailable"))
    out = tmp_path / "alarm.md"
    assert cli.main(["--site", "https://site.test", "--out", str(out)]) == 1
    assert "ALARM" in out.read_text(encoding="utf-8")


def test_the_drill_alarms_even_when_everything_is_current(monkeypatch):
    from tools import check_site_staleness as cli
    monkeypatch.setattr(site_status, "today_ist", lambda: date(2026, 11, 5))
    monkeypatch.setattr(site_status, "fetch", lambda url, **kw:
                        _Resp(200, page("2026-11-04")) if "/api/" not in url
                        else _Resp(200, payload=api("2026-11-04")))
    assert cli.main(["--site", "https://site.test"]) == 0
    assert cli.main(["--site", "https://site.test", "--drill"]) == 1


# ── the publish step ─────────────────────────────────────────────────────────


def test_publish_waits_for_the_page_to_show_the_new_run():
    replies = iter([_Resp(200, page("2026-09-28")), _Resp(200, page("2026-11-04"))])
    ok, seen = publish_site.wait_until_fresh(
        "https://site.test", "/", date(2026, 11, 4),
        fetch=lambda url, **kw: next(replies), sleep=lambda s: None)
    assert ok and seen == "2026-11-04"


def test_publish_fails_when_the_page_never_moves():
    ok, seen = publish_site.wait_until_fresh(
        "https://site.test", "/", date(2026, 11, 4), attempts=3,
        fetch=lambda url, **kw: _Resp(200, page("2026-09-28")),
        sleep=lambda s: None)
    assert not ok and "2026-09-28" in seen


def test_publish_fails_on_an_error_page():
    ok, seen = publish_site.wait_until_fresh(
        "https://site.test", "/", date(2026, 11, 4), attempts=2,
        fetch=lambda url, **kw: _Resp(500), sleep=lambda s: None)
    assert not ok and "500" in seen


def test_every_stock_page_is_published_with_its_name_encoded():
    paths = publish_site.page_paths(["M&M.NS", "TCS.NS"])
    assert paths == ["/", "/methodology", "/stocks/M%26M.NS", "/stocks/TCS.NS"]


# ── the workflows ────────────────────────────────────────────────────────────


def _workflows():
    for path in sorted((ROOT / ".github" / "workflows").glob("*.yml")):
        yield path.name, yaml.safe_load(path.read_text(encoding="utf-8"))


def test_no_workflow_runs_on_a_floating_runner_label():
    for name, wf in _workflows():
        for job, spec in wf["jobs"].items():
            assert "latest" not in str(spec["runs-on"]), (name, job)


def test_the_daily_job_publishes_after_it_writes():
    wf = yaml.safe_load((ROOT / ".github/workflows/daily-pipeline.yml")
                        .read_text(encoding="utf-8"))
    steps = [s.get("name", "") for s in wf["jobs"]["daily-forecast"]["steps"]]
    run = steps.index("Run daily pipeline")
    publish = next(i for i, s in enumerate(steps) if s.startswith("Publish to the site"))
    assert publish == run + 1


def test_the_alarm_is_scheduled_and_raises_an_issue_on_failure():
    wf = yaml.safe_load((ROOT / ".github/workflows/site-staleness.yml")
                        .read_text(encoding="utf-8"))
    on = wf[True] if True in wf else wf["on"]          # YAML 1.1 reads `on` as True
    assert on["schedule"][0]["cron"] == "30 3 * * *"
    steps = wf["jobs"]["check"]["steps"]
    raise_step = next(s for s in steps if s.get("name") == "Raise the alarm as an issue")
    assert raise_step["if"] == "failure()"
    assert "repository_owner" in raise_step["run"]
