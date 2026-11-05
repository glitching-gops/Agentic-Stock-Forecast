"""
tools/publish_site.py — make the public site show the run that just finished.

Called by the daily workflow after the pipeline has written. It does what
`web/app/api/revalidate/route.ts` has described since 2026-08-19 and nothing
ever did:

  1. WAKE RENDER and read what the API now serves. The runner has no 60 s
     ceiling, so it can wait out the ~82 s cold start a Vercel function cannot.
  2. POST /api/revalidate with the shared secret, which marks every page stale.
  3. REQUEST every page while Render is still warm, so each one regenerates
     inside its 60 s cap, and VERIFY each page's "Last run" stamp now equals
     the API's. A revalidation call that returns 200 proves nothing on its own.

Exits 1 when any page is still showing an older run, so a publication failure
turns the job red instead of leaving yesterday's page up for a month.

Needs SITE_URL and REVALIDATE_SECRET (both already GitHub secrets); API_BASE_URL
defaults to the Render service.
"""

from __future__ import annotations

import os
import sys
import time
from pathlib import Path
from urllib.parse import quote

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from tools import site_status  # noqa: E402

#: Attempts per page. The first request after a revalidation may still be
#: answered from the stale copy while the new one renders behind it.
PAGE_ATTEMPTS = 5
PAGE_PAUSE_S = 6


def page_paths(tickers: list[str]) -> list[str]:
    """The pages that carry the status line and the forecast data."""
    return ["/", "/methodology"] + [f"/stocks/{quote(t, safe='.-')}" for t in tickers]


def wait_until_fresh(site: str, path: str, expected, *, attempts=PAGE_ATTEMPTS,
                     pause=PAGE_PAUSE_S, fetch=site_status.fetch,
                     sleep=time.sleep) -> tuple[bool, str]:
    """True once `path` shows a "Last run" on `expected`; else the last reading."""
    seen = "never read"
    for i in range(attempts):
        try:
            r = fetch(f"{site}{path}", timeouts=(60,))
            if r.status_code == 200:
                shown = site_status.site_last_run(r.text)
                if shown == expected:
                    return True, shown.isoformat()
                seen = f"shows {shown.isoformat()}"
            else:
                seen = f"HTTP {r.status_code}"
        except (ConnectionError, site_status.Unreadable) as exc:
            seen = str(exc)[:160]
        if i < attempts - 1:
            sleep(pause)
    return False, seen


def main() -> int:
    site = (os.environ.get("SITE_URL") or "").rstrip("/")
    secret = os.environ.get("REVALIDATE_SECRET")
    api = (os.environ.get("API_BASE_URL") or site_status.DEFAULT_API).rstrip("/")
    if not site or not secret:
        print("SITE_URL and REVALIDATE_SECRET must both be set.", file=sys.stderr)
        return 1

    # 1. Wake Render and read the run the site should now show.
    r = site_status.fetch(f"{api}/api/forecasts")
    if r.status_code != 200:
        print(f"API {api}/api/forecasts answered HTTP {r.status_code}: "
              f"{r.text[:200]}", file=sys.stderr)
        return 1
    payload = r.json()
    expected = site_status.api_last_run(payload)
    tickers = sorted({f["ticker"] for f in payload["forecasts"]})
    print(f"API serves the run of {expected.isoformat()} for {len(tickers)} tickers")

    # 2. Mark every page stale.
    r = site_status.fetch(f"{site}/api/revalidate", method="POST",
                          headers={"x-revalidate-secret": secret})
    if r.status_code != 200:
        print(f"POST /api/revalidate answered HTTP {r.status_code}: {r.text[:200]}"
              + (" - the GitHub and Vercel REVALIDATE_SECRET values differ"
                 if r.status_code == 401 else ""), file=sys.stderr)
        return 1
    print(f"revalidated: {r.text[:200]}")

    # 3. Regenerate each page while Render is warm, and check what it shows.
    stale = []
    for path in page_paths(tickers):
        fresh, seen = wait_until_fresh(site, path, expected)
        if not fresh:
            stale.append(f"{path}: {seen}")
    total = len(tickers) + 2
    print(f"{total - len(stale)} of {total} pages show the run of "
          f"{expected.isoformat()}")
    for line in stale:
        print(f"  STALE {line}", file=sys.stderr)
    return 1 if stale else 0


if __name__ == "__main__":
    sys.exit(main())
