"""
tools/check_site_staleness.py — fail loudly when the public site goes stale.

Run by .github/workflows/site-staleness.yml every morning at 09:00 IST, before
NSE opens. Reads the home page as a visitor sees it and the API as Vercel sees
it, counts NSE sessions since each one's last run (`tools/site_status.py`), and
exits 1 on any alarm - including any value it could not read. The workflow
turns a failure into a GitHub issue that @mentions the repository owner.

    python tools/check_site_staleness.py                # the real check
    python tools/check_site_staleness.py --drill        # prove the alert path
    python tools/check_site_staleness.py --out alarm.md # also write the report
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from tools import site_status  # noqa: E402


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[1])
    parser.add_argument("--site", default=os.environ.get("SITE_URL"))
    parser.add_argument("--api", default=os.environ.get("API_BASE_URL")
                        or site_status.DEFAULT_API)
    parser.add_argument("--pushed-at", default=os.environ.get("REPO_PUSHED_AT"),
                        help="the repository's pushed_at, for the 60-day rule")
    parser.add_argument("--out", help="write the markdown report here")
    parser.add_argument("--drill", action="store_true",
                        help="raise a labelled test alarm to prove delivery")
    args = parser.parse_args(argv)

    if not args.site:
        print("SITE_URL is not set; the site layer cannot be checked.",
              file=sys.stderr)
        return 1
    site, api = args.site.rstrip("/"), args.api.rstrip("/")

    site_html = site_error = api_payload = api_error = None
    try:
        r = site_status.fetch(f"{site}/")
        if r.status_code == 200:
            site_html = r.text
        else:
            site_error = f"HTTP {r.status_code}"
    except ConnectionError as exc:
        site_error = str(exc)
    try:
        r = site_status.fetch(f"{api}/api/forecasts")
        if r.status_code == 200:
            api_payload = r.json()
        else:
            api_error = f"HTTP {r.status_code}: {r.text[:160]}"
    except (ConnectionError, ValueError) as exc:
        api_error = str(exc)

    verdict = site_status.judge(
        site_html=site_html, site_error=site_error,
        api_payload=api_payload, api_error=api_error,
        today=site_status.today_ist(), pushed_at=args.pushed_at)
    if args.drill:
        verdict.alarms.insert(0, "DRILL: a deliberate test alarm, raised to "
                                 "prove this notification reaches you. "
                                 "Nothing is wrong unless another line says so.")

    title = ("Site staleness check: ALARM" if not verdict.ok
             else "Site staleness check: OK")
    report = verdict.markdown(title)
    print(report)
    if args.out:
        Path(args.out).write_text(report, encoding="utf-8")
    summary = os.environ.get("GITHUB_STEP_SUMMARY")
    if summary:
        with open(summary, "a", encoding="utf-8") as f:
            f.write(report)
    return 0 if verdict.ok else 1


if __name__ == "__main__":
    sys.exit(main())
