"""Capa semantica para planificar consultas vivas de NBA."""

from __future__ import annotations

import json
import re
import unicodedata
from dataclasses import dataclass
from datetime import date, timedelta
from functools import lru_cache
from typing import Any

from .config import PROJECT_ROOT


@dataclass(frozen=True)
class NbaQueryPlan:
    intent: str
    confidence: float
    team_id: int | None = None
    team_name: str | None = None
    player_id: int | None = None
    player_name: str | None = None
    conference: str | None = None
    division: str | None = None
    playoff_round: str | None = None
    stat: str | None = None
    season: str | None = None
    rank: int | None = None
    limit: int | None = None
    target_date: date | None = None
    reason: str = ""

    def cache_key(self, question: str) -> str:
        parts = [
            self.intent,
            str(self.team_id or ""),
            str(self.player_id or ""),
            self.conference or "",
            self.division or "",
            self.playoff_round or "",
            self.stat or "",
            self.season or "",
            str(self.rank or ""),
            str(self.limit or ""),
            self.target_date.isoformat() if self.target_date else "",
            normalize_query(question),
        ]
        return ":".join(parts)


@lru_cache(maxsize=1)
def load_nba_semantics() -> dict[str, Any]:
    path = PROJECT_ROOT / "config" / "nba_semantics.json"
    return json.loads(path.read_text(encoding="utf-8"))


def normalize_query(text: str) -> str:
    without_accents = strip_accents(text)
    return re.sub(r"\s+", " ", without_accents.lower()).strip()


def strip_accents(text: str) -> str:
    return "".join(
        char
        for char in unicodedata.normalize("NFKD", text)
        if not unicodedata.combining(char)
    )


def semantic_terms(group: str) -> tuple[str, ...]:
    data = load_nba_semantics()
    values = data.get(group, [])
    if isinstance(values, list):
        return tuple(str(value) for value in values)
    return tuple()


def intent_terms(intent: str) -> tuple[str, ...]:
    data = load_nba_semantics()
    values = data.get("intents", {}).get(intent, [])
    return tuple(str(value) for value in values)


def has_any(text: str, terms: tuple[str, ...]) -> bool:
    lowered = normalize_query(text)
    return any(contains_term(lowered, term) for term in terms)


def contains_term(normalized_text: str, term: str) -> bool:
    """Busca aliases completos sin confundir fragmentos como ``ast`` en ``hasta``."""
    normalized_term = normalize_query(term)
    if not normalized_term:
        return False
    return bool(re.search(rf"(?<!\w){re.escape(normalized_term)}(?!\w)", normalized_text))


def find_conference(text: str) -> str | None:
    lowered = normalize_query(text)
    for conference, aliases in load_nba_semantics().get("conferences", {}).items():
        if any(contains_term(lowered, alias) for alias in aliases):
            return str(conference)
    return None


def find_division(text: str) -> str | None:
    lowered = normalize_query(text)
    for division, aliases in load_nba_semantics().get("divisions", {}).items():
        if any(contains_term(lowered, alias) for alias in aliases):
            return str(division)
    return None


def has_live_intent(text: str) -> bool:
    return any(
        has_any(text, intent_terms(intent))
        for intent in (
            "standings",
            "schedule",
            "scoreboard",
            "recent_games",
            "roster",
            "player_stats",
            "team_record",
            "league_leaders",
            "league_average",
            "champion",
            "playoff_picture",
            "playoff_start",
            "playoff_progression",
            "mvp",
        )
    )


def find_stat(text: str) -> str | None:
    lowered = normalize_query(text)
    for stat, aliases in load_nba_semantics().get("stat_aliases", {}).items():
        if any(contains_term(lowered, alias) for alias in aliases):
            return str(stat)
    return None


def find_rank(text: str) -> int | None:
    lowered = normalize_query(text)
    ordinal_words = {
        "primero": 1,
        "primer": 1,
        "segundo": 2,
        "tercero": 3,
        "tercer": 3,
        "cuarto": 4,
        "quinto": 5,
        "sexto": 6,
        "septimo": 7,
        "octavo": 8,
        "noveno": 9,
        "decimo": 10,
    }
    for word, rank in ordinal_words.items():
        if re.search(rf"\b{word}\b", lowered):
            return rank
    match = re.search(r"\b(?:puesto|posicion|rank|ranking|numero|nº|n°)\s*(\d{1,2})\b", lowered)
    if match:
        return int(match.group(1))
    match = re.search(r"\b(\d{1,2})(?:o|º|ª|st|nd|rd|th)\b", lowered)
    if match:
        return int(match.group(1))
    return None


def find_limit(text: str) -> int | None:
    lowered = normalize_query(text)
    match = re.search(r"\b(?:top|los|las|primeros|primeras)\s+(\d{1,2})\b", lowered)
    if match:
        val = int(match.group(1))
        if 1 <= val <= 25:
            return val
    match = re.search(
        r"\b(\d{1,2})\s+(?:mejores|primeros|primeras|maximos|maximas|principales|lideres|anotadores|reboteadores|asistentes|triplistas)\b",
        lowered,
    )
    if match:
        val = int(match.group(1))
        if 1 <= val <= 25:
            return val
    return None


def find_season(text: str) -> str | None:
    lowered = normalize_query(text)
    explicit_full = re.search(r"\b(20\d{2})\s*[-/]\s*(20\d{2})\b", lowered)
    if explicit_full:
        start_year = int(explicit_full.group(1))
        end_year = int(explicit_full.group(2))
        return f"{start_year}-{str(end_year)[-2:]}"

    explicit = re.search(r"\b(20\d{2})\s*[-/]\s*(\d{2})\b", lowered)
    if explicit:
        start_year = int(explicit.group(1))
        end_suffix = int(explicit.group(2))
        return f"{start_year}-{end_suffix:02d}"

    short_explicit = re.search(r"\b(\d{2})\s*[-/]\s*(\d{2})\b", lowered)
    if short_explicit:
        start_suffix = int(short_explicit.group(1))
        end_suffix = int(short_explicit.group(2))
        start_century = 2000 if start_suffix < 80 else 1900
        start_year = start_century + start_suffix
        if end_suffix == (start_year + 1) % 100:
            return f"{start_year}-{end_suffix:02d}"

    season_match = re.search(r"\b(?:temporada|season)\s*(?:20)?(\d{2})\b", lowered)
    if season_match:
        end_year = 2000 + int(season_match.group(1))
        start_year = end_year - 1
        return f"{start_year}-{str(end_year)[-2:]}"

    year_match = re.search(r"\b(?:en|del|de)\s+(?:el\s+)?(20\d{2})\b", lowered)
    if year_match:
        end_year = int(year_match.group(1))
        start_year = end_year - 1
        return f"{start_year}-{str(end_year)[-2:]}"

    short_year_match = re.search(r"\b(?:en|del|de)\s+(?:el\s+)?(\d{2})\b", lowered)
    if short_year_match:
        end_year = 2000 + int(short_year_match.group(1))
        start_year = end_year - 1
        return f"{start_year}-{str(end_year)[-2:]}"

    standalone_year = re.search(r"\b(20\d{2})\b", lowered)
    if standalone_year:
        end_year = int(standalone_year.group(1))
        start_year = end_year - 1
        return f"{start_year}-{str(end_year)[-2:]}"
    return None


def find_playoff_round(text: str) -> str | None:
    lowered = normalize_query(text)
    for item in load_nba_semantics().get("playoff_rounds", []):
        label = str(item.get("label") or "")
        aliases = [label, *item.get("aliases", [])]
        if any(normalize_query(alias) in lowered for alias in aliases):
            return label
    return None


def playoff_round_rank(label: str) -> int:
    normalized = normalize_query(label)
    for item in load_nba_semantics().get("playoff_rounds", []):
        item_label = str(item.get("label") or "")
        aliases = [item_label, *item.get("aliases", [])]
        if any(normalized == normalize_query(alias) for alias in aliases):
            return int(item.get("rank") or 0)
    return 0


def normalize_playoff_round_label(label: str) -> str:
    normalized = normalize_query(label)
    for item in load_nba_semantics().get("playoff_rounds", []):
        item_label = str(item.get("label") or "")
        aliases = [item_label, *item.get("aliases", [])]
        if any(normalize_query(alias) in normalized for alias in aliases):
            return item_label
    return label.strip() or "Playoffs"


def question_date(text: str, today: date | None = None) -> date:
    return parse_question_date(text, today=today) or (today or date.today())


def parse_question_date(text: str, today: date | None = None) -> date | None:
    """Extrae fechas expresas sin convertir una fecha invalida en hoy silenciosamente."""
    lowered = normalize_query(text)
    today = today or date.today()
    if any(contains_term(lowered, term) for term in ("ayer", "yesterday")):
        return today - timedelta(days=1)
    if any(contains_term(lowered, term) for term in ("manana", "tomorrow")):
        return today + timedelta(days=1)
    if any(contains_term(lowered, term) for term in ("hoy", "today", "tonight")):
        return today
    iso_match = re.search(r"\b(20\d{2})-(\d{1,2})-(\d{1,2})\b", lowered)
    if iso_match:
        try:
            return date(*(int(value) for value in iso_match.groups()))
        except ValueError:
            return None
    match = re.search(r"\b(\d{1,2})[/-](\d{1,2})(?:[/-](\d{2,4}))?\b", lowered)
    if match:
        first = int(match.group(1))
        second = int(match.group(2))
        year = int(match.group(3)) if match.group(3) else today.year
        if year < 100:
            year += 2000
        day, month = (second, first) if second > 12 and first <= 12 else (first, second)
        try:
            return date(year, month, day)
        except ValueError:
            return None
    return None


def has_date_reference(text: str) -> bool:
    lowered = normalize_query(text)
    return (
        any(contains_term(lowered, term) for term in ("hoy", "ayer", "manana", "today", "tomorrow", "yesterday", "tonight"))
        or bool(re.search(r"\b(?:20\d{2}-\d{1,2}-\d{1,2}|\d{1,2}[/-]\d{1,2}(?:[/-]\d{2,4})?)\b", lowered))
    )


def plan_nba_query(
    question: str,
    team: dict[str, Any] | None = None,
    player: dict[str, Any] | None = None,
) -> NbaQueryPlan | None:
    lowered = normalize_query(question)
    if not (has_any(question, semantic_terms("live_terms")) or has_live_intent(question)):
        return None
    if has_any(question, semantic_terms("policy_terms")) and not has_live_intent(question):
        return None

    team_id = int(team["id"]) if team and team.get("id") is not None else None
    team_name = str(team.get("full_name") or "") if team else None
    player_id = int(player["id"]) if player and player.get("id") is not None else None
    player_name = str(player.get("full_name") or "") if player else None
    conference = find_conference(question)
    division = find_division(question)
    playoff_round = find_playoff_round(question)
    stat = find_stat(question)
    season = find_season(question)
    rank = find_rank(question)
    limit = find_limit(question)
    date_referenced = has_date_reference(question)
    target_date = parse_question_date(question) if date_referenced else None

    if has_any(question, intent_terms("champion")):
        return NbaQueryPlan(
            intent="champion",
            confidence=0.86,
            season=season,
            reason="champion_terms",
        )
    if has_any(question, intent_terms("mvp")):
        return NbaQueryPlan(
            intent="mvp_candidates",
            confidence=0.82,
            stat=stat or "EFF",
            season=season,
            reason="mvp_terms",
        )
    if not player and (stat or has_any(question, ("lider", "lideres", "leaders", "maximo", "maximos", "top"))) and has_any(question, intent_terms("league_leaders")):
        return NbaQueryPlan(
            intent="league_leaders",
            confidence=0.86,
            stat=stat or "PTS",
            season=season,
            rank=rank,
            limit=limit,
            reason="league_leader_terms",
        )
    if not player and not team and stat and has_any(question, intent_terms("league_average")):
        return NbaQueryPlan(
            intent="league_average",
            confidence=0.78,
            stat=stat,
            season=season,
            reason="league_average_terms",
        )
    if player and has_any(question, intent_terms("player_stats")):
        return NbaQueryPlan(
            intent="player_stats",
            confidence=0.9,
            player_id=player_id,
            player_name=player_name,
            stat=stat,
            season=season,
            reason="player_stats_terms",
        )
    if "playoff" in lowered and has_any(question, intent_terms("playoff_start")):
        return NbaQueryPlan(intent="playoff_schedule", confidence=0.86, reason="playoff_start")
    if team and playoff_round and (
        "playoff" in lowered or has_any(question, intent_terms("playoff_progression"))
    ):
        return NbaQueryPlan(
            intent="playoff_team_path",
            confidence=0.9,
            team_id=team_id,
            team_name=team_name,
            playoff_round=playoff_round,
            reason="team_playoff_round",
        )
    if "playoff" in lowered and has_any(question, intent_terms("playoff_picture")):
        return NbaQueryPlan(
            intent="playoff_picture",
            confidence=0.82,
            conference=conference,
            reason="playoff_picture_terms",
        )
    if has_any(question, intent_terms("standings")):
        return NbaQueryPlan(
            intent="standings",
            confidence=0.82,
            team_id=team_id,
            team_name=team_name,
            conference=conference,
            division=division,
            season=season,
            rank=rank,
            reason="standings_terms",
        )
    if team and has_any(question, intent_terms("team_record")):
        return NbaQueryPlan(
            intent="standings",
            confidence=0.84,
            team_id=team_id,
            team_name=team_name,
            season=season,
            reason="team_record_terms",
        )
    if has_any(question, intent_terms("schedule")):
        if date_referenced and target_date is None:
            return None
        return NbaQueryPlan(
            intent="schedule",
            confidence=0.86,
            team_id=team_id,
            team_name=team_name,
            season=season,
            target_date=target_date,
            reason="schedule_terms",
        )
    if has_any(question, intent_terms("scoreboard")) and has_date_reference(question):
        if target_date is None:
            return None
        return NbaQueryPlan(
            intent="scoreboard",
            confidence=0.86,
            team_id=team_id,
            team_name=team_name,
            target_date=target_date,
            reason="scoreboard_date_terms",
        )
    if team and has_any(question, intent_terms("recent_games")):
        return NbaQueryPlan(
            intent="team_games",
            confidence=0.82,
            team_id=team_id,
            team_name=team_name,
            reason="recent_games_terms",
        )
    if team and (has_any(question, intent_terms("roster")) or has_any(question, intent_terms("position_roster"))):
        return NbaQueryPlan(
            intent="roster",
            confidence=0.8,
            team_id=team_id,
            team_name=team_name,
            reason="roster_terms",
        )
    if player and has_any(question, intent_terms("player_stats")):
        return NbaQueryPlan(
            intent="player_stats",
            confidence=0.68,
            player_id=player_id,
            player_name=player_name,
            stat=stat,
            season=season,
            reason="recognized_player_fallback",
        )
    if team and has_any(question, intent_terms("team_stats")):
        return NbaQueryPlan(
            intent="team_stats",
            confidence=0.64,
            team_id=team_id,
            team_name=team_name,
            reason="recognized_team_fallback",
        )
    if has_any(question, intent_terms("scoreboard")):
        return NbaQueryPlan(
            intent="scoreboard",
            confidence=0.7,
            target_date=parse_question_date(question) or date.today(),
            reason="scoreboard_terms",
        )
    return None
