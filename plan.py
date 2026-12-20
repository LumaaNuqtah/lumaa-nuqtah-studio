"""Decides whether this workflow run should make an episode, and for which slot.
Manual run: always, slot m<run number>; with the test input (TEST=yes) the tag is test-... so the dashboard never
publishes it and the history skips it.  Scheduled tick (every 30 min): the first slot in config.json whose time has
come (within window_hours) and that has no release yet today. Writes run/slot/tag to GITHUB_OUTPUT."""
import datetime
import json
import os
import urllib.error
import urllib.request
from zoneinfo import ZoneInfo

RIYADH = ZoneInfo("Asia/Riyadh")
REPO = os.environ["GITHUB_REPOSITORY"]
TOKEN = os.environ["GH_TOKEN"]


def tag_exists(tag):
    req = urllib.request.Request(f"https://api.github.com/repos/{REPO}/releases/tags/{tag}",
                                 headers={"Authorization": f"Bearer {TOKEN}", "Accept": "application/vnd.github+json"})
    try:
        urllib.request.urlopen(req, timeout=30)
        return True
    except urllib.error.HTTPError as e:
        if e.code == 404:
            return False
        raise


def decide():
    now = datetime.datetime.now(RIYADH)
    date = now.strftime("%Y-%m-%d")
    if os.environ.get("GITHUB_EVENT_NAME") == "workflow_dispatch":
        slot = "m" + os.environ.get("GITHUB_RUN_NUMBER", "0")
        if os.environ.get("TEST", "").strip().lower() in ("yes", "true", "1", "نعم"):
            return True, slot, f"test-{date}-{slot}", "manual test run (not published)"
        return True, slot, f"ep-{date}-{slot}", "manual run"
    cfg = json.load(open("config.json", encoding="utf-8"))
    if not cfg.get("enabled", True):
        return False, "", "", "schedule switched off in config.json"
    window = datetime.timedelta(hours=float(cfg.get("window_hours", 3)))
    for i, t in enumerate(cfg.get("times", [])):
        hh, mm = (int(x) for x in t.split(":"))
        due = now.replace(hour=hh, minute=mm, second=0, microsecond=0)
        slot, tag = f"s{i + 1}", f"ep-{date}-s{i + 1}"
        if due <= now < due + window and not tag_exists(tag):
            return True, slot, tag, f"slot {slot} due at {t}"
    return False, "", "", "nothing due now"


if __name__ == "__main__":
    run, slot, tag, why = decide()
    print(f"run={run} slot={slot} tag={tag} ({why})")
    with open(os.environ["GITHUB_OUTPUT"], "a", encoding="utf-8") as f:
        f.write(f"run={'true' if run else 'false'}\nslot={slot}\ntag={tag}\n")
