"""Every number the library uses, in one place so each can be changed."""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from datetime import datetime, timedelta, timezone
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

TIME_FORMAT = "%Y-%m-%dT%H:%M:%S"


@dataclass(frozen=True)
class Config:
    timezone: str = "UTC"
    user_name: str = "the user"
    # batching
    batch_window_s: int = 300
    batch_max: int = 6
    max_item_chars: int = 2000
    # tags
    tag_vocab: tuple[str, ...] = ("work", "family", "health", "money", "hobby", "travel", "home")
    tag_min_confidence: float = 0.5
    # entity resolution
    link_min_score: float = 0.62
    close_gap: float = 0.12
    reduced_link_factor: float = 0.8
    repeat_mentions: int = 2
    # facts
    multi_valued: frozenset[str] = frozenset(
        {"likes", "uses", "enjoys", "plays", "follows", "owns", "speaks", "works_on", "knows"}
    )
    single_valued: frozenset[str] = frozenset(
        {"lives_in", "works_at", "occupation", "hourly_rate", "partner", "email_provider", "due_date", "status"}
    )
    preference_predicates: frozenset[str] = frozenset({"likes", "dislikes", "prefers", "avoids", "enjoys"})
    default_confidence: float = 0.7
    manual_confidence: float = 0.3
    # dedupe and decay
    dedupe_bump: float = 0.03
    confidence_cap: float = 0.95
    decay_period_days: int = 14
    decay_step: float = 0.04
    decay_floor: float = 0.25
    # curator and summaries
    curator_lookback_days: int = 7
    curator_call_cap: int = 6
    max_insights: int = 4
    facts_shown: int = 4
    facts_shown_with_summary: int = 2
    summary_new_facts: int = 3
    summary_refresh_days: int = 21
    summary_cap: int = 3
    # audit
    stale_days: int = 30
    dismissed_days: int = 30
    tag_once_min_items: int = 5
    audit_max_per_kind: int = 5
    # recall
    recall_budget: int = 900
    retrieval_min_share: float = 0.4
    journal_days: int = 7
    neighbour_factor: float = 0.5
    max_hits: int = 6

    def with_(self, **changes: object) -> "Config":
        return replace(self, **changes)

    def tz(self) -> timezone | ZoneInfo:
        try:
            return ZoneInfo(self.timezone)
        except ZoneInfoNotFoundError:
            return timezone.utc


class Clock:
    """The real clock, in UTC. Tests and the demo use FakeClock."""

    def now(self) -> datetime:
        return datetime.now(timezone.utc).replace(microsecond=0, tzinfo=None)


@dataclass
class FakeClock(Clock):
    current: datetime = field(default_factory=lambda: datetime(2026, 11, 2, 9, 0, 0))

    def now(self) -> datetime:
        return self.current

    def advance(self, **kw: float) -> datetime:
        self.current += timedelta(**kw)
        return self.current

    def set(self, value: datetime) -> None:
        self.current = value


def stamp(moment: datetime) -> str:
    return moment.strftime(TIME_FORMAT)


def parse_stamp(text: str) -> datetime:
    return datetime.strptime(text[:19], TIME_FORMAT)


def local_day(moment: datetime, cfg: Config) -> str:
    """The calendar day (YYYY-MM-DD) of a UTC moment in the configured zone."""
    return moment.replace(tzinfo=timezone.utc).astimezone(cfg.tz()).strftime("%Y-%m-%d")


def local_time(moment: datetime, cfg: Config) -> str:
    return moment.replace(tzinfo=timezone.utc).astimezone(cfg.tz()).strftime("%H:%M")
