"""Herramientas ligeras para enriquecer el RAG con datos vivos de NBA Stats."""

from __future__ import annotations

import math
import re
import time
import unicodedata
from dataclasses import dataclass, replace
from datetime import date, datetime, timedelta
from functools import lru_cache
from typing import Any

from .config import NBA_API_CACHE_TTL_SECONDS
from .models import RagError
from .nba_semantics import (
    NbaQueryPlan,
    normalize_playoff_round_label as semantic_playoff_round_label,
    normalize_query as semantic_normalize_query,
    plan_nba_query,
    playoff_round_rank as semantic_playoff_round_rank,
    question_date as semantic_question_date,
)

NBA_API_TIMEOUT_SECONDS = 12
MAX_ROWS_FOR_PROMPT = 8
_NBA_API_CACHE: dict[str, tuple[float, list["NbaApiResult"]]] = {}
_ENDPOINT_CACHE: dict[str, tuple[float, Any]] = {}
FALLBACK_ACTIVE_PLAYERS = (
    {"id": 1630559, "full_name": "Austin Reaves"},
    {"id": 1629029, "full_name": "Luka Doncic"},
    {"id": 2544, "full_name": "LeBron James"},
)
FALLBACK_TEAMS = (
    {"id": 1610612737, "full_name": "Atlanta Hawks", "nickname": "Hawks", "city": "Atlanta", "abbreviation": "ATL"},
    {"id": 1610612738, "full_name": "Boston Celtics", "nickname": "Celtics", "city": "Boston", "abbreviation": "BOS"},
    {"id": 1610612742, "full_name": "Dallas Mavericks", "nickname": "Mavericks", "city": "Dallas", "abbreviation": "DAL"},
    {"id": 1610612744, "full_name": "Golden State Warriors", "nickname": "Warriors", "city": "Golden State", "abbreviation": "GSW"},
    {"id": 1610612746, "full_name": "LA Clippers", "nickname": "Clippers", "city": "LA", "abbreviation": "LAC"},
    {"id": 1610612747, "full_name": "Los Angeles Lakers", "nickname": "Lakers", "city": "Los Angeles", "abbreviation": "LAL"},
    {"id": 1610612748, "full_name": "Miami Heat", "nickname": "Heat", "city": "Miami", "abbreviation": "MIA"},
    {"id": 1610612749, "full_name": "Milwaukee Bucks", "nickname": "Bucks", "city": "Milwaukee", "abbreviation": "MIL"},
    {"id": 1610612752, "full_name": "New York Knicks", "nickname": "Knicks", "city": "New York", "abbreviation": "NYK"},
    {"id": 1610612756, "full_name": "Phoenix Suns", "nickname": "Suns", "city": "Phoenix", "abbreviation": "PHX"},
    {"id": 1610612757, "full_name": "Portland Trail Blazers", "nickname": "Trail Blazers", "city": "Portland", "abbreviation": "POR"},
)


@dataclass
class NbaApiResult:
    kind: str
    title: str
    summary: str
    rows: list[dict[str, Any]]
    fields: list[str]
    source: str = "NBA Stats API"
    error: str | None = None
    cache_hit: bool = False


def maybe_fetch_nba_api(question: str) -> list[NbaApiResult]:
    """Decide si una pregunta necesita datos vivos y ejecuta una llamada concreta."""
    plan = build_nba_query_plan(question)
    if not plan:
        return []
    try:
        return cached_fetch_nba_api_results(question, plan)
    except RagError as exc:
        return [
            NbaApiResult(
                kind="error",
                title="NBA API no disponible",
                summary="La pregunta parecia requerir datos vivos, pero NBA API no esta disponible.",
                rows=[],
                fields=[],
                error=str(exc),
            )
        ]
    except Exception as exc:  # noqa: BLE001
        return [
            NbaApiResult(
                kind="error",
                title="NBA API no disponible",
                summary="No se pudo completar la llamada a NBA Stats en esta consulta.",
                rows=[],
                fields=[],
                error=str(exc),
            )
        ]


def cached_fetch_nba_api_results(question: str, plan: NbaQueryPlan) -> list[NbaApiResult]:
    if NBA_API_CACHE_TTL_SECONDS <= 0:
        return fetch_nba_api_results(question, plan)
    key = plan.cache_key(question)
    now = time.monotonic()
    cached = _NBA_API_CACHE.get(key)
    if cached and now - cached[0] <= NBA_API_CACHE_TTL_SECONDS:
        return clone_results(cached[1], cache_hit=True)
    results = fetch_nba_api_results(question, plan)
    _NBA_API_CACHE[key] = (now, clone_results(results, cache_hit=False))
    return results


def clone_results(results: list[NbaApiResult], cache_hit: bool | None = None) -> list[NbaApiResult]:
    cloned = []
    for result in results:
        rows = [dict(row) for row in result.rows]
        cloned.append(
            replace(
                result,
                rows=rows,
                fields=list(result.fields),
                cache_hit=result.cache_hit if cache_hit is None else cache_hit,
            )
        )
    return cloned


def endpoint_cache_get(key: str) -> Any | None:
    if NBA_API_CACHE_TTL_SECONDS <= 0:
        return None
    cached = _ENDPOINT_CACHE.get(key)
    if not cached:
        return None
    cached_at, value = cached
    if time.monotonic() - cached_at > NBA_API_CACHE_TTL_SECONDS:
        _ENDPOINT_CACHE.pop(key, None)
        return None
    return value


def endpoint_cache_set(key: str, value: Any) -> Any:
    if NBA_API_CACHE_TTL_SECONDS > 0:
        _ENDPOINT_CACHE[key] = (time.monotonic(), value)
    return value


def detect_nba_api_intent(question: str) -> str | None:
    plan = build_nba_query_plan(question)
    return plan.intent if plan else None


def build_nba_query_plan(question: str) -> NbaQueryPlan | None:
    return plan_nba_query(question, team=find_team(question), player=find_player(question))


def asks_league_policy_or_competitive_balance(question: str) -> bool:
    lowered = normalize_query(question)
    policy_terms = (
        "medida",
        "medidas",
        "evitar",
        "impedir",
        "demasiado poder",
        "poder baloncestistico",
        "poder baloncestico",
        "competitive balance",
        "paridad",
        "igualdad competitiva",
        "equilibrio competitivo",
        "equipo se hace muy bueno",
        "equipo demasiado bueno",
        "dinastia",
        "dinastía",
        "tank",
        "tanking",
        "salary cap",
        "luxury tax",
        "apron",
        "draft",
    )
    return any(term in lowered for term in policy_terms)


def fetch_nba_api_results(question: str, plan: NbaQueryPlan) -> list[NbaApiResult]:
    ensure_nba_api_installed()
    intent = plan.intent
    if intent == "standings":
        return [fetch_standings(question)]
    if intent == "mvp_candidates":
        return [fetch_mvp_candidates(plan.stat or "EFF")]
    if intent == "playoff_picture":
        return [fetch_playoff_picture(question)]
    if intent == "playoff_team_path":
        team = find_team(question)
        if not team:
            raise RagError("Para consultar una ronda de playoffs necesito reconocer un equipo.")
        return [fetch_team_playoff_path(team)]
    if intent == "playoff_schedule":
        return [fetch_schedule(question, playoffs_only=True)]
    if intent == "schedule":
        team = find_team(question)
        return [fetch_schedule(question, team=team)]
    if intent == "scoreboard":
        team = find_team(question)
        return [fetch_scoreboard(question, team, target_date=plan.target_date)]
    if intent == "roster":
        team = find_team(question)
        if not team:
            raise RagError("Para consultar roster necesito que la pregunta mencione un equipo.")
        return [fetch_roster(team)]
    if intent == "player_stats":
        player = find_player(question)
        if not player:
            raise RagError("Para consultar estadísticas de jugador necesito reconocer un nombre NBA.")
        return [fetch_player_stats(player)]
    if intent == "team_games":
        team = find_team(question)
        if not team:
            raise RagError("Para consultar partidos recientes necesito reconocer una franquicia NBA.")
        return [fetch_team_game_log(team)]
    if intent == "team_stats":
        team = find_team(question)
        if not team:
            raise RagError("Para consultar estadísticas de equipo necesito reconocer una franquicia NBA.")
        if wants_recent_games(question):
            return [fetch_team_game_log(team)]
        return [fetch_team_stats(team)]
    return []


def ensure_nba_api_installed() -> None:
    try:
        import nba_api  # noqa: F401
    except ImportError as exc:
        raise RagError(
            "Falta la dependencia nba_api. Instala dependencias con: "
            "python3 -m pip install -r requirements.txt"
        ) from exc


@lru_cache(maxsize=1)
def active_players() -> tuple[dict[str, Any], ...]:
    try:
        from nba_api.stats.static import players
    except ImportError:
        return tuple(dict(player) for player in FALLBACK_ACTIVE_PLAYERS)

    return tuple(dict(player) for player in players.get_active_players())


@lru_cache(maxsize=1)
def nba_teams() -> tuple[dict[str, Any], ...]:
    try:
        from nba_api.stats.static import teams
    except ImportError:
        return tuple(dict(team) for team in FALLBACK_TEAMS)

    return tuple(dict(team) for team in teams.get_teams())


def current_nba_season(today: date | None = None) -> str:
    today = today or date.today()
    start_year = today.year if today.month >= 10 else today.year - 1
    return f"{start_year}-{str(start_year + 1)[-2:]}"


def normalize_query(text: str) -> str:
    return semantic_normalize_query(text)


def strip_accents(text: str) -> str:
    return "".join(
        char
        for char in unicodedata.normalize("NFKD", text)
        if not unicodedata.combining(char)
    )


def asks_player_or_per_game_stats(question: str) -> bool:
    lowered = normalize_query(question)
    stat_terms = (
        "stats",
        "estadisticas",
        "promedia",
        "promedio",
        "por partido",
        "per game",
        "ppg",
        "puntos",
        "rebotes",
        "asistencias",
        "robos",
        "tapones",
    )
    return any(term in lowered for term in stat_terms)


def asks_team_record(question: str) -> bool:
    lowered = normalize_query(question)
    return any(term in lowered for term in ("ganado", "ganados", "ganan", "victoria", "victorias", "wins", "record", "balance"))


def asks_playoff_picture(question: str) -> bool:
    lowered = normalize_query(question)
    return "playoff" in lowered and any(
        term in lowered
        for term in ("clasificado", "clasificados", "clasifica", "clasifican", "quien", "quienes", "equipos")
    )


def asks_playoff_start(question: str) -> bool:
    lowered = normalize_query(question)
    return "playoff" in lowered and any(term in lowered for term in ("cuando", "empieza", "empiezan", "inicio", "inician"))


def asks_playoff_round_status(question: str) -> bool:
    lowered = normalize_query(question)
    round_terms = (
        "primera ronda",
        "first round",
        "semifinal",
        "semifinales",
        "semis",
        "conference semifinals",
        "finales de conferencia",
        "final de conferencia",
        "conference finals",
        "nba finals",
        "finales nba",
        "final de la nba",
        "ronda",
        "serie",
    )
    progression_terms = (
        "clasificado",
        "clasificados",
        "clasifica",
        "clasifican",
        "pasado",
        "pasan",
        "avanzo",
        "avanzó",
        "avanzan",
        "llego",
        "llegó",
        "llegan",
        "eliminado",
        "eliminados",
    )
    return any(term in lowered for term in round_terms) and (
        "playoff" in lowered or any(term in lowered for term in progression_terms)
    )


def asks_position_roster(question: str) -> bool:
    lowered = normalize_query(question)
    position_terms = (
        "base",
        "escolta",
        "alero",
        "ala pivot",
        "ala-pivot",
        "ala pivote",
        "ala-pivote",
        "pivot",
        "pivote",
        "center",
        "guard",
        "forward",
    )
    return any(term in lowered for term in position_terms)


def asks_schedule(question: str) -> bool:
    lowered = normalize_query(question)
    return any(term in lowered for term in ("cuando juega", "cuando juegan", "proximo partido", "siguiente partido", "calendario"))


def asks_scoreboard(question: str) -> bool:
    lowered = normalize_query(question)
    if "por partido" in lowered or "per game" in lowered:
        return False
    return any(term in lowered for term in ("marcador", "resultado", "score", "hoy", "ayer", "manana"))


def wants_recent_games(question: str) -> bool:
    lowered = normalize_query(question)
    return any(term in lowered for term in ("ultimos", "últimos", "reciente", "partidos", "resultados"))


def question_date(question: str) -> date:
    return semantic_question_date(question)


def find_player(question: str) -> dict[str, Any] | None:
    lowered = normalize_query(question)
    for player in active_players():
        full_name = player.get("full_name", "")
        if full_name and normalize_query(full_name) in lowered:
            return player
    # Fallback menos estricto para consultas tipo "stats de LeBron".
    words = set(re.findall(r"[a-zA-ZÀ-ÿ'.-]+", lowered))
    candidates = []
    for player in active_players():
        full_name = normalize_query(str(player.get("full_name", "")))
        parts = [part for part in re.findall(r"[a-zA-ZÀ-ÿ'.-]+", full_name) if len(part) > 2]
        if parts and any(part in words for part in parts):
            candidates.append((len(set(parts) & words), player))
    if candidates:
        candidates.sort(key=lambda item: item[0], reverse=True)
        return candidates[0][1]
    return None


def find_team(question: str) -> dict[str, Any] | None:
    lowered = normalize_query(question)
    raw_question = question
    unsafe_abbreviations = {"POR"}
    for team in nba_teams():
        aliases = {
            str(team.get("full_name", "")).lower(),
            str(team.get("nickname", "")).lower(),
            str(team.get("city", "")).lower(),
        }
        if any(alias and re.search(rf"\b{re.escape(alias)}\b", lowered) for alias in aliases):
            return team
        abbreviation = str(team.get("abbreviation", "")).upper()
        if abbreviation and abbreviation not in unsafe_abbreviations:
            if re.search(rf"\b{re.escape(abbreviation)}\b", raw_question, flags=re.IGNORECASE):
                return team
    return None


def fetch_standings(question: str) -> NbaApiResult:
    season = current_nba_season()
    records = cached_standings_records(season)
    team = find_team(question)
    if team:
        rows = [row for row in records if str(row.get("TeamID")) == str(team["id"])]
        title = f"Clasificación NBA {season}: {team['full_name']}"
    else:
        rows = []
        for conference in ("East", "West"):
            conference_rows = [
                row for row in records if str(row.get("Conference")) == conference
            ]
            rows.extend(
                sorted(
                    conference_rows,
                    key=lambda row: int_or_zero(row.get("PlayoffRank")),
                )[:5]
            )
        title = f"Clasificación NBA {season}"
    fields = ["TeamCity", "TeamName", "Conference", "PlayoffRank", "WINS", "LOSSES", "WinPCT", "HOME", "ROAD", "L10"]
    compact_rows = project_rows(rows, fields)
    return NbaApiResult(
        kind="standings",
        title=title,
        summary=f"Balance y posición de temporada regular {season}.",
        rows=compact_rows,
        fields=fields,
    )


def fetch_playoff_picture(question: str) -> NbaApiResult:
    season = current_nba_season()
    season_id = "2" + season.split("-")[0]
    rows = cached_playoff_picture_records(season_id)

    conference = requested_conference(question)
    if conference:
        rows = [row for row in rows if str(row.get("CONFERENCE")) == conference]

    wants_clinched = any(term in normalize_query(question) for term in ("clasificado", "clasificados", "clasifica", "clasifican"))
    if wants_clinched:
        clinched_rows = [row for row in rows if truthy_flag(row.get("CLINCHED_PLAYOFFS"))]
        if clinched_rows:
            rows = clinched_rows

    rows = sorted(rows, key=lambda row: int_or_zero(row.get("RANK")))
    fields = ["CONFERENCE", "RANK", "TEAM", "WINS", "LOSSES", "PCT", "CLINCHED_PLAYOFFS", "CLINCHED_CONFERENCE", "CLINCHED_DIVISION"]
    label = f" {conference}" if conference else ""
    return NbaApiResult(
        kind="playoff_picture",
        title=f"Playoff picture NBA {season}{label}",
        summary="Clasificación actual de playoff picture según NBA Stats.",
        rows=project_rows(rows, fields),
        fields=fields,
    )


def fetch_schedule(
    question: str,
    team: dict[str, Any] | None = None,
    playoffs_only: bool = False,
) -> NbaApiResult:
    season = current_nba_season()
    rows = cached_schedule_records(season)
    today = date.today()
    filtered = []
    for row in rows:
        game_date = parse_schedule_date(row.get("gameDate") or row.get("gameDateUTC"))
        if not game_date:
            continue
        if playoffs_only:
            label_text = " ".join(
                str(row.get(field, ""))
                for field in ("gameLabel", "gameSubLabel", "seriesText")
            ).lower()
            playoff_markers = ("first round", "semifinals", "conference finals", "nba finals")
            if not any(marker in label_text for marker in playoff_markers):
                continue
        elif game_date < today:
            continue
        if team and str(team["id"]) not in {
            str(row.get("homeTeam_teamId")),
            str(row.get("awayTeam_teamId")),
        }:
            continue
        filtered.append(schedule_row(row, game_date))

    filtered.sort(key=lambda row: str(row.get("fecha")))
    if not playoffs_only:
        filtered = filtered[:5]
    elif filtered:
        first_date = filtered[0].get("fecha")
        filtered = [row for row in filtered if row.get("fecha") == first_date][:8]

    title_team = f" de {team['full_name']}" if team else ""
    title_prefix = "Inicio de playoffs NBA" if playoffs_only else "Próximos partidos NBA"
    fields = ["fecha", "visitante", "PTS visitante", "local", "PTS local", "estado", "arena", "etiqueta"]
    return NbaApiResult(
        kind="schedule",
        title=f"{title_prefix}{title_team} {season}",
        summary="Calendario oficial de la temporada según NBA Stats.",
        rows=project_rows(filtered, fields),
        fields=fields,
    )


def fetch_scoreboard(
    question: str,
    team: dict[str, Any] | None = None,
    target_date: date | None = None,
) -> NbaApiResult:
    from nba_api.stats.endpoints import scoreboardv2

    target_date = target_date or question_date(question)
    endpoint = scoreboardv2.ScoreboardV2(
        game_date=target_date.strftime("%m/%d/%Y"),
        league_id="00",
        day_offset=0,
        timeout=NBA_API_TIMEOUT_SECONDS,
    )
    frames = endpoint.get_data_frames()
    games = dataframe_records(frames[0]) if frames else []
    lines = dataframe_records(frames[1]) if len(frames) > 1 else []
    line_by_game: dict[str, list[dict[str, Any]]] = {}
    for line in lines:
        line_by_game.setdefault(str(line.get("GAME_ID")), []).append(line)

    rows = []
    for game in games:
        line_rows = line_by_game.get(str(game.get("GAME_ID")), [])
        if team and str(team["id"]) not in {str(row.get("TEAM_ID")) for row in line_rows}:
            continue
        visitor = next((row for row in line_rows if str(row.get("TEAM_ID")) == str(game.get("VISITOR_TEAM_ID"))), {})
        home = next((row for row in line_rows if str(row.get("TEAM_ID")) == str(game.get("HOME_TEAM_ID"))), {})
        rows.append(
            {
                "visitante": team_label(visitor),
                "PTS visitante": visitor.get("PTS", ""),
                "local": team_label(home),
                "PTS local": home.get("PTS", ""),
                "estado": game.get("GAME_STATUS_TEXT", ""),
                "arena": game.get("ARENA_NAME", ""),
            }
        )
    title_team = f" de {team['full_name']}" if team else ""
    fields = ["visitante", "PTS visitante", "local", "PTS local", "estado", "arena"]
    return NbaApiResult(
        kind="scoreboard",
        title=f"Partidos NBA{title_team} - {target_date.isoformat()}",
        summary=f"{len(rows)} partido(s) encontrados para la fecha consultada.",
        rows=rows[:MAX_ROWS_FOR_PROMPT],
        fields=fields,
    )


def fetch_player_stats(player: dict[str, Any]) -> NbaApiResult:
    rows = cached_player_career_records(int(player["id"]))
    season = current_nba_season()
    selected = [row for row in rows if row.get("SEASON_ID") == season]
    if not selected and rows:
        selected = [rows[-1]]
    fields = ["SEASON_ID", "TEAM_ABBREVIATION", "GP", "MIN", "PTS", "REB", "AST", "STL", "BLK", "FG_PCT", "FG3_PCT", "FT_PCT"]
    return NbaApiResult(
        kind="player_stats",
        title=f"Estadísticas de {player['full_name']}",
        summary="Fila de temporada regular más reciente disponible en NBA Stats.",
        rows=project_rows(selected, fields),
        fields=fields,
    )


def fetch_team_stats(team: dict[str, Any]) -> NbaApiResult:
    season = current_nba_season()
    rows = [
        row
        for row in cached_team_stats_records(season)
        if str(row.get("TEAM_ID")) == str(team["id"])
    ]
    fields = ["TEAM_NAME", "GP", "W", "L", "W_PCT", "PTS", "REB", "AST", "STL", "BLK", "FG_PCT", "FG3_PCT", "PLUS_MINUS"]
    return NbaApiResult(
        kind="team_stats",
        title=f"Estadísticas de {team['full_name']} {season}",
        summary="Promedios por partido de temporada regular.",
        rows=project_rows(rows, fields),
        fields=fields,
    )


def fetch_mvp_candidates(stat: str = "EFF") -> NbaApiResult:
    season = current_nba_season()
    rows = cached_league_leaders_records(season, stat or "EFF")[:8]
    fields = ["RANK", "PLAYER", "TEAM", "GP", "MIN", "PTS", "REB", "AST", "EFF"]
    return NbaApiResult(
        kind="mvp_candidates",
        title=f"Candidatos MVP NBA {season}",
        summary=(
            "NBA Stats no expone el ganador oficial del MVP vigente en este endpoint; "
            "se muestran líderes/candidatos por eficiencia y producción de temporada regular."
        ),
        rows=project_rows(rows, fields),
        fields=fields,
    )


def fetch_team_game_log(team: dict[str, Any]) -> NbaApiResult:
    season = current_nba_season()
    rows = cached_team_game_log_records(int(team["id"]), season)[:5]
    fields = ["GAME_DATE", "MATCHUP", "WL", "PTS", "REB", "AST", "FG_PCT", "FG3_PCT"]
    return NbaApiResult(
        kind="team_games",
        title=f"Últimos partidos de {team['full_name']} {season}",
        summary="Últimos 5 partidos de temporada regular disponibles.",
        rows=project_rows(rows, fields),
        fields=fields,
    )


def fetch_team_playoff_path(team: dict[str, Any]) -> NbaApiResult:
    season = current_nba_season()
    rows = cached_schedule_records(season)
    filtered = []
    for row in rows:
        if str(team["id"]) not in {
            str(row.get("homeTeam_teamId")),
            str(row.get("awayTeam_teamId")),
        }:
            continue
        label_text = " ".join(
            str(row.get(field, ""))
            for field in ("gameLabel", "gameSubLabel", "seriesText")
        )
        if playoff_round_rank(label_text) <= 0:
            continue
        game_date = parse_schedule_date(row.get("gameDate") or row.get("gameDateUTC"))
        if not game_date:
            continue
        compact = schedule_row(row, game_date)
        compact["ronda"] = normalize_playoff_round_label(label_text)
        filtered.append(compact)

    filtered.sort(key=lambda row: str(row.get("fecha")))
    fields = ["fecha", "ronda", "visitante", "PTS visitante", "local", "PTS local", "estado", "arena"]
    return NbaApiResult(
        kind="playoff_team_path",
        title=f"Playoffs de {team['full_name']} {season}",
        summary="Partidos de playoffs del equipo según calendario NBA Stats.",
        rows=project_rows(filtered, fields),
        fields=fields,
    )


def fetch_roster(team: dict[str, Any]) -> NbaApiResult:
    season = current_nba_season()
    rows = cached_roster_records(int(team["id"]), season)
    fields = ["PLAYER", "NUM", "POSITION", "HEIGHT", "WEIGHT", "EXP", "SCHOOL"]
    return NbaApiResult(
        kind="roster",
        title=f"Plantilla de {team['full_name']} {season}",
        summary="Roster actual de la temporada consultada según NBA Stats.",
        rows=project_rows(rows, fields)[:15],
        fields=fields,
    )


def cached_standings_records(season: str) -> list[dict[str, Any]]:
    key = f"standings:{season}"
    cached = endpoint_cache_get(key)
    if cached is not None:
        return [dict(row) for row in cached]
    from nba_api.stats.endpoints import leaguestandingsv3

    endpoint = leaguestandingsv3.LeagueStandingsV3(
        league_id="00",
        season=season,
        season_type="Regular Season",
        timeout=NBA_API_TIMEOUT_SECONDS,
    )
    records = dataframe_records(endpoint.get_data_frames()[0])
    endpoint_cache_set(key, [dict(row) for row in records])
    return records


def cached_playoff_picture_records(season_id: str) -> list[dict[str, Any]]:
    key = f"playoff_picture:{season_id}"
    cached = endpoint_cache_get(key)
    if cached is not None:
        return [dict(row) for row in cached]
    from nba_api.stats.endpoints import playoffpicture

    endpoint = playoffpicture.PlayoffPicture(
        season_id=season_id,
        league_id="00",
        timeout=NBA_API_TIMEOUT_SECONDS,
    )
    frames = endpoint.get_data_frames()
    rows = []
    for frame in frames[2:4]:
        rows.extend(dataframe_records(frame))
    endpoint_cache_set(key, [dict(row) for row in rows])
    return rows


def cached_schedule_records(season: str) -> list[dict[str, Any]]:
    key = f"schedule:{season}"
    cached = endpoint_cache_get(key)
    if cached is not None:
        return [dict(row) for row in cached]
    from nba_api.stats.endpoints import scheduleleaguev2

    endpoint = scheduleleaguev2.ScheduleLeagueV2(
        league_id="00",
        season=season,
        timeout=NBA_API_TIMEOUT_SECONDS,
    )
    records = dataframe_records(endpoint.get_data_frames()[0])
    endpoint_cache_set(key, [dict(row) for row in records])
    return records


def cached_player_career_records(player_id: int) -> list[dict[str, Any]]:
    key = f"player_career:{player_id}:per_game"
    cached = endpoint_cache_get(key)
    if cached is not None:
        return [dict(row) for row in cached]
    from nba_api.stats.endpoints import playercareerstats

    endpoint = playercareerstats.PlayerCareerStats(
        player_id=player_id,
        per_mode36="PerGame",
        timeout=NBA_API_TIMEOUT_SECONDS,
    )
    records = dataframe_records(endpoint.get_data_frames()[0])
    endpoint_cache_set(key, [dict(row) for row in records])
    return records


def cached_team_stats_records(season: str) -> list[dict[str, Any]]:
    key = f"team_stats:{season}:per_game"
    cached = endpoint_cache_get(key)
    if cached is not None:
        return [dict(row) for row in cached]
    from nba_api.stats.endpoints import leaguedashteamstats

    endpoint = leaguedashteamstats.LeagueDashTeamStats(
        season=season,
        per_mode_detailed="PerGame",
        season_type_all_star="Regular Season",
        timeout=NBA_API_TIMEOUT_SECONDS,
    )
    records = dataframe_records(endpoint.get_data_frames()[0])
    endpoint_cache_set(key, [dict(row) for row in records])
    return records


def cached_league_leaders_records(season: str, stat: str = "EFF") -> list[dict[str, Any]]:
    stat = stat if stat in {"PTS", "REB", "AST", "STL", "BLK", "EFF"} else "EFF"
    key = f"league_leaders:{season}:per_game:{stat}"
    cached = endpoint_cache_get(key)
    if cached is not None:
        return [dict(row) for row in cached]
    from nba_api.stats.endpoints import leagueleaders

    endpoint = leagueleaders.LeagueLeaders(
        season=season,
        per_mode48="PerGame",
        stat_category_abbreviation=stat,
        timeout=NBA_API_TIMEOUT_SECONDS,
    )
    records = dataframe_records(endpoint.get_data_frames()[0])
    endpoint_cache_set(key, [dict(row) for row in records])
    return records


def cached_team_game_log_records(team_id: int, season: str) -> list[dict[str, Any]]:
    key = f"team_game_log:{team_id}:{season}"
    cached = endpoint_cache_get(key)
    if cached is not None:
        return [dict(row) for row in cached]
    from nba_api.stats.endpoints import teamgamelog

    endpoint = teamgamelog.TeamGameLog(
        team_id=team_id,
        season=season,
        season_type_all_star="Regular Season",
        timeout=NBA_API_TIMEOUT_SECONDS,
    )
    records = dataframe_records(endpoint.get_data_frames()[0])
    endpoint_cache_set(key, [dict(row) for row in records])
    return records


def cached_roster_records(team_id: int, season: str) -> list[dict[str, Any]]:
    key = f"roster:{team_id}:{season}"
    cached = endpoint_cache_get(key)
    if cached is not None:
        return [dict(row) for row in cached]
    from nba_api.stats.endpoints import commonteamroster

    endpoint = commonteamroster.CommonTeamRoster(
        team_id=team_id,
        season=season,
        timeout=NBA_API_TIMEOUT_SECONDS,
    )
    records = dataframe_records(endpoint.get_data_frames()[0])
    endpoint_cache_set(key, [dict(row) for row in records])
    return records


def dataframe_records(frame: Any) -> list[dict[str, Any]]:
    records = frame.to_dict("records")
    return [{str(key): clean_value(value) for key, value in row.items()} for row in records]


def project_rows(rows: list[dict[str, Any]], fields: list[str]) -> list[dict[str, Any]]:
    return [{field: clean_value(row.get(field, "")) for field in fields} for row in rows]


def clean_value(value: Any) -> Any:
    if value is None:
        return ""
    try:
        if hasattr(value, "item"):
            value = value.item()
    except Exception:
        pass
    if isinstance(value, float):
        if math.isnan(value):
            return ""
        return round(value, 3)
    if isinstance(value, datetime):
        return value.date().isoformat()
    return value


def parse_schedule_date(value: Any) -> date | None:
    text = str(value or "").strip()
    if not text:
        return None
    for fmt in ("%m/%d/%Y %H:%M:%S", "%Y-%m-%dT%H:%M:%SZ"):
        try:
            return datetime.strptime(text, fmt).date()
        except ValueError:
            continue
    return None


def schedule_row(row: dict[str, Any], game_date: date) -> dict[str, Any]:
    away = f"{row.get('awayTeam_teamCity', '')} {row.get('awayTeam_teamName', '')}".strip()
    home = f"{row.get('homeTeam_teamCity', '')} {row.get('homeTeam_teamName', '')}".strip()
    game_status = int_or_zero(row.get("gameStatus"))
    away_score = row.get("awayTeam_score", "") if game_status == 3 else ""
    home_score = row.get("homeTeam_score", "") if game_status == 3 else ""
    return {
        "fecha": game_date.isoformat(),
        "visitante": away,
        "PTS visitante": away_score,
        "local": home,
        "PTS local": home_score,
        "estado": row.get("gameStatusText", ""),
        "arena": row.get("arenaName", ""),
        "etiqueta": row.get("gameLabel") or row.get("seriesText") or "",
    }


def requested_conference(question: str) -> str | None:
    lowered = normalize_query(question)
    if any(term in lowered for term in ("este", "east", "costa este", "conferencia este")):
        return "East"
    if any(term in lowered for term in ("oeste", "west", "costa oeste", "conferencia oeste")):
        return "West"
    return None


def truthy_flag(value: Any) -> bool:
    try:
        return float(value) == 1.0
    except (TypeError, ValueError):
        return str(value).strip().lower() in {"1", "true", "yes", "y"}


def int_or_zero(value: Any) -> int:
    try:
        return int(value)
    except (TypeError, ValueError):
        return 0


def team_label(row: dict[str, Any]) -> str:
    city = str(row.get("TEAM_CITY_NAME", "") or "").strip()
    name = str(row.get("TEAM_NAME", "") or "").strip()
    abbreviation = str(row.get("TEAM_ABBREVIATION", "") or "").strip()
    if city or name:
        return f"{city} {name}".strip()
    return abbreviation


def deterministic_api_answer(question: str, results: list[NbaApiResult]) -> str | None:
    if len(results) != 1 or results[0].error:
        return None
    result = results[0]
    if result.kind == "player_stats":
        return player_stats_answer(question, result)
    if result.kind == "mvp_candidates":
        return mvp_candidates_answer(result)
    if result.kind == "standings":
        return standings_answer(question, result)
    if result.kind == "playoff_picture":
        return playoff_picture_answer(result)
    if result.kind == "playoff_team_path":
        return playoff_team_path_answer(question, result)
    if result.kind == "schedule":
        return schedule_answer(result)
    if result.kind == "scoreboard":
        return scoreboard_answer(result)
    if result.kind == "roster":
        return roster_answer(question, result)
    if result.kind in {"team_stats", "team_games"}:
        return team_stats_answer(result)
    return None


def player_stats_answer(question: str, result: NbaApiResult) -> str | None:
    if not result.rows:
        return f"No he encontrado estadísticas de temporada para esa consulta. [NBA API 1]"
    row = result.rows[0]
    player_name = result.title.removeprefix("Estadísticas de ").strip()
    lowered = normalize_query(question)
    stat_map = (
        ("puntos", "PTS", "puntos por partido"),
        ("ppg", "PTS", "puntos por partido"),
        ("rebotes", "REB", "rebotes por partido"),
        ("asistencias", "AST", "asistencias por partido"),
        ("robos", "STL", "robos por partido"),
        ("tapones", "BLK", "tapones por partido"),
        ("bloqueos", "BLK", "tapones por partido"),
    )
    for token, field, label in stat_map:
        if token in lowered and row.get(field) != "":
            return f"{player_name} tiene {row[field]} {label} en {row.get('SEASON_ID', 'la temporada consultada')}. [NBA API 1]"
    return (
        f"{player_name} promedia {row.get('PTS', '-')} puntos, {row.get('REB', '-')} rebotes "
        f"y {row.get('AST', '-')} asistencias en {row.get('SEASON_ID', 'la temporada consultada')}. [NBA API 1]"
    )


def mvp_candidates_answer(result: NbaApiResult) -> str:
    if not result.rows:
        return "No he encontrado líderes de temporada para estimar candidatos MVP. [NBA API 1]"
    top = result.rows[0]
    candidates = [
        f"{row.get('PLAYER')} ({row.get('TEAM')}, EFF {row.get('EFF')}, {row.get('PTS')} PTS, {row.get('REB')} REB, {row.get('AST')} AST)"
        for row in result.rows[:5]
    ]
    return (
        "NBA Stats no confirma aquí el ganador oficial del MVP vigente; como referencia por producción/eficiencia, "
        f"el líder es {top.get('PLAYER')} y el top de candidatos es: "
        + "; ".join(candidates)
        + ". [NBA API 1]"
    )


def standings_answer(question: str, result: NbaApiResult) -> str | None:
    if not result.rows:
        return "No he encontrado clasificación para esa consulta. [NBA API 1]"
    lowered = normalize_query(question)
    if len(result.rows) == 1:
        row = result.rows[0]
        team = f"{row.get('TeamCity', '')} {row.get('TeamName', '')}".strip()
        if asks_team_record(question):
            return f"{team} han ganado {row.get('WINS')} partidos y han perdido {row.get('LOSSES')} en la temporada regular consultada. [NBA API 1]"
        return (
            f"{team} va {row.get('WINS')}-{row.get('LOSSES')}, puesto {row.get('PlayoffRank')} "
            f"de la conferencia {row.get('Conference')}. [NBA API 1]"
        )
    if "clasificacion" in lowered or "clasificacion" in strip_accents(lowered):
        teams = [
            f"{row.get('Conference')} {row.get('PlayoffRank')}. {row.get('TeamCity')} {row.get('TeamName')} ({row.get('WINS')}-{row.get('LOSSES')})"
            for row in result.rows[:10]
        ]
        return "Clasificación destacada: " + "; ".join(teams) + ". [NBA API 1]"
    return None


def playoff_picture_answer(result: NbaApiResult) -> str:
    if not result.rows:
        return "No he encontrado equipos clasificados en el playoff picture consultado. [NBA API 1]"
    teams = [
        f"{row.get('RANK')}. {row.get('TEAM')} ({row.get('WINS')}-{row.get('LOSSES')})"
        for row in result.rows[:10]
    ]
    conference = result.rows[0].get("CONFERENCE", "la conferencia") if result.rows else "la conferencia"
    return f"En {conference}, los equipos marcados como clasificados son: " + "; ".join(teams) + ". [NBA API 1]"


def playoff_team_path_answer(question: str, result: NbaApiResult) -> str:
    if not result.rows:
        return "No he encontrado partidos de playoffs para ese equipo en la temporada consultada. [NBA API 1]"

    target_round = requested_playoff_round(question)
    team_name = result.title.removeprefix("Playoffs de ").rsplit(" ", 1)[0].strip()
    round_rows: dict[str, list[dict[str, Any]]] = {}
    for row in result.rows:
        label = str(row.get("ronda") or row.get("etiqueta") or "")
        round_rows.setdefault(label, []).append(row)

    reached_rounds = sorted(
        round_rows,
        key=playoff_round_rank,
    )
    highest_round = reached_rounds[-1]

    if target_round:
        target_reached = any(playoff_round_rank(label) >= playoff_round_rank(target_round) for label in reached_rounds)
        if target_reached:
            rows = next(
                rows
                for label, rows in round_rows.items()
                if playoff_round_rank(label) >= playoff_round_rank(target_round)
            )
            detail = playoff_series_summary(team_name, rows)
            return f"Sí: {team_name} aparece en {target_round}; {detail}. [NBA API 1]"
        detail = playoff_series_summary(team_name, round_rows[highest_round])
        return (
            f"No: según los partidos de playoffs disponibles, {team_name} llegó hasta {highest_round}; "
            f"{detail}. [NBA API 1]"
        )

    detail = playoff_series_summary(team_name, round_rows[highest_round])
    return f"{team_name} llegó hasta {highest_round}; {detail}. [NBA API 1]"


def requested_playoff_round(question: str) -> str | None:
    lowered = normalize_query(question)
    if any(term in lowered for term in ("nba finals", "finales nba", "final de la nba")):
        return "NBA Finals"
    if any(term in lowered for term in ("finales de conferencia", "final de conferencia", "conference finals")):
        return "Conference Finals"
    if any(term in lowered for term in ("semifinal", "semifinales", "semis", "conference semifinals")):
        return "Conference Semifinals"
    if any(term in lowered for term in ("primera ronda", "first round")):
        return "First Round"
    return None


def normalize_playoff_round_label(label: str) -> str:
    lowered = normalize_query(label)
    if "nba finals" in lowered:
        return "NBA Finals"
    if "conf. finals" in lowered or "conference finals" in lowered:
        return "Conference Finals"
    if "conf. semifinals" in lowered or "conference semifinals" in lowered or "semifinals" in lowered:
        return "Conference Semifinals"
    if "first round" in lowered:
        return "First Round"
    return label.strip() or "Playoffs"


def playoff_round_rank(label: str) -> int:
    normalized = normalize_playoff_round_label(label)
    order = {
        "First Round": 1,
        "Conference Semifinals": 2,
        "Conference Finals": 3,
        "NBA Finals": 4,
    }
    return order.get(normalized, 0)


def playoff_series_summary(team_name: str, rows: list[dict[str, Any]]) -> str:
    if not rows:
        return "sin partidos detallados"
    opponent = ""
    wins = 0
    losses = 0
    for row in rows:
        away = str(row.get("visitante") or "")
        home = str(row.get("local") or "")
        away_pts = int_or_zero(row.get("PTS visitante"))
        home_pts = int_or_zero(row.get("PTS local"))
        if not opponent:
            opponent = home if team_name in away else away
        if not away_pts and not home_pts:
            continue
        team_is_away = team_name in away
        team_pts = away_pts if team_is_away else home_pts
        opp_pts = home_pts if team_is_away else away_pts
        if team_pts > opp_pts:
            wins += 1
        elif opp_pts > team_pts:
            losses += 1
    opponent_text = f" contra {opponent}" if opponent else ""
    record_text = f" ({wins}-{losses})" if wins or losses else ""
    return f"su última serie registrada fue{opponent_text}{record_text}"


def schedule_answer(result: NbaApiResult) -> str:
    if not result.rows:
        return "No he encontrado partidos en el calendario para esa consulta. [NBA API 1]"
    games = []
    for row in result.rows[:5]:
        score = ""
        if row.get("PTS visitante") != "" or row.get("PTS local") != "":
            score = f" ({row.get('PTS visitante', '')}-{row.get('PTS local', '')})"
        games.append(
            f"{row.get('fecha')}: {row.get('visitante')} vs {row.get('local')}"
            f"{score}, {row.get('estado')}"
        )
    return "; ".join(games) + ". [NBA API 1]"


def scoreboard_answer(result: NbaApiResult) -> str:
    if not result.rows:
        return "No he encontrado partidos para esa fecha. [NBA API 1]"
    games = [
        f"{row.get('visitante')} {row.get('PTS visitante', '')} - {row.get('local')} {row.get('PTS local', '')} ({row.get('estado')})"
        for row in result.rows[:6]
    ]
    return "; ".join(games) + ". [NBA API 1]"


def roster_answer(question: str, result: NbaApiResult) -> str:
    if not result.rows:
        return "No he encontrado plantilla para esa consulta. [NBA API 1]"
    lowered = normalize_query(question)
    if asks_position_roster(question):
        candidates = roster_position_candidates(lowered, result.rows)
        if not candidates:
            return (
                "NBA Stats no marca un jugador exacto para esa posición en el roster consultado; "
                "solo devuelve etiquetas genéricas de posición. [NBA API 1]"
            )
        names = [f"{row.get('PLAYER')} ({row.get('POSITION')})" for row in candidates[:5]]
        return (
            "NBA Stats usa etiquetas genéricas de posición; los candidatos del roster para esa posición son: "
            + ", ".join(names)
            + ". [NBA API 1]"
        )
    names = [str(row.get("PLAYER")) for row in result.rows[:12]]
    return "Plantilla consultada: " + ", ".join(names) + ". [NBA API 1]"


def roster_position_candidates(lowered_question: str, rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    if any(term in lowered_question for term in ("base", "guard", "escolta")):
        markers = ("G",)
    elif any(term in lowered_question for term in ("alero", "ala pivot", "ala-pivot", "ala pivote", "ala-pivote", "forward")):
        markers = ("F", "F-G", "F-C")
    elif any(term in lowered_question for term in ("pivot", "pivote", "center")):
        markers = ("C", "F-C")
    else:
        markers = ()
    if not markers:
        return rows
    candidates = []
    for row in rows:
        position = str(row.get("POSITION", "")).upper()
        if any(marker in position for marker in markers):
            candidates.append(row)
    return candidates


def team_stats_answer(result: NbaApiResult) -> str | None:
    if not result.rows:
        return "No he encontrado estadísticas para ese equipo. [NBA API 1]"
    row = result.rows[0]
    if result.kind == "team_games":
        games = [
            f"{item.get('GAME_DATE')} {item.get('MATCHUP')}: {item.get('WL')}, {item.get('PTS')} puntos"
            for item in result.rows[:5]
        ]
        return "Últimos partidos: " + "; ".join(games) + ". [NBA API 1]"
    return (
        f"{row.get('TEAM_NAME')} promedia {row.get('PTS')} puntos, {row.get('REB')} rebotes "
        f"y {row.get('AST')} asistencias por partido; balance {row.get('W')}-{row.get('L')}. [NBA API 1]"
    )


def nba_api_results_to_prompt(results: list[NbaApiResult]) -> str:
    if not results:
        return ""
    blocks = []
    for index, result in enumerate(results, start=1):
        if result.error:
            blocks.append(f"[NBA API {index}] {result.title}\nError: {result.error}")
            continue
        rows = result.rows[:MAX_ROWS_FOR_PROMPT]
        row_lines = []
        for row in rows:
            values = [f"{field}: {row.get(field, '')}" for field in result.fields if field in row]
            row_lines.append("- " + "; ".join(values))
        if not row_lines:
            row_lines.append("- Sin filas devueltas para esta consulta.")
        blocks.append(
            f"[NBA API {index}] {result.title}\n"
            f"Fuente: {result.source}\n"
            f"Cache: {'sí' if result.cache_hit else 'no'}\n"
            f"Resumen: {result.summary}\n"
            + "\n".join(row_lines)
        )
    return "\n\n".join(blocks)


def nba_api_results_to_dict(results: list[NbaApiResult]) -> list[dict[str, Any]]:
    return [
        {
            "kind": result.kind,
            "title": result.title,
            "summary": result.summary,
            "rows": result.rows,
            "fields": result.fields,
            "source": result.source,
            "error": result.error,
            "cache_hit": result.cache_hit,
        }
        for result in results
    ]
