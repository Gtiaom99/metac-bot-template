"""Read-only: when do tournament questions open and close, and did we forecast them? Posts nothing."""
import asyncio
from collections import Counter
from datetime import datetime, timedelta, timezone

from forecasting_tools import ApiFilter, MetaculusClient

client = MetaculusClient()
now = datetime.now(timezone.utc)


def utc(d):
    return d if d is None or d.tzinfo else d.replace(tzinfo=timezone.utc)


for tid in (client.CURRENT_AI_COMPETITION_ID, client.CURRENT_MINIBENCH_ID):
    qs = asyncio.run(client.get_questions_matching_filter(ApiFilter(allowed_tournaments=[tid])))
    print(f"\n=== {tid}: {len(qs)} questions; states {Counter(str(q.state) for q in qs)}")
    print("forecast by us:", sum(bool(q.already_forecasted) for q in qs))
    rows = sorted([(utc(q.open_time), utc(q.close_time)) for q in qs if q.open_time and q.close_time])
    if not rows:
        continue
    hours = sorted((c - o).total_seconds() / 3600 for o, c in rows)
    print("open window hours min/p50/p90/max:", *(round(hours[int(f * (len(hours) - 1))], 2) for f in (0, 0.5, 0.9, 1)))
    print("first open", rows[0][0], "| last open", rows[-1][0], "| now", now)
    print("opened per day, last 30 days:", sorted(Counter(str(o.date()) for o, _ in rows if o > now - timedelta(days=30)).items()))
    since = datetime(2026, 12, 17, 21, 0, tzinfo=timezone.utc)
    recent = [r for r in rows if r[1] > since]
    print(f"open at some point since the bot was switched on (17 Dec 21:00 UTC): {len(recent)}")
    for o, c in recent[:60]:
        print("  ", o, "->", c)
