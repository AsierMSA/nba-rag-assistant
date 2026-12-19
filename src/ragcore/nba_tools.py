"""Herramientas ligeras para enriquecer el RAG con datos vivos de NBA Stats."""

from __future__ import annotations

import math
import sys
import time
from collections import OrderedDict
from dataclasses import replace
from datetime import date, datetime, timedelta
from typing import Any, Callable

from .config import NBA_API_CACHE_TTL_SECONDS
from .models import RagError
from .nba_answering import deterministic_api_answer
from .nba_entities import find_player, find_team, lookup_player_by_name
from .nba_formatting import nba_api_results_to_dict, nba_api_results_to_prompt
from .nba_intents import NBA_INTENT_SPECS
from .nba_models import MAX_ROWS_FOR_PROMPT, NbaApiResult
from .nba_semantics import (
    NbaQueryPlan,
    find_division,
    normalize_playoff_round_label as semantic_playoff_round_label,
    normalize_query as semantic_normalize_query,
    plan_nba_query,
    playoff_round_rank as semantic_playoff_round_rank,
    question_date as semantic_question_date,
)

NBA_API_TIMEOUT_SECONDS = 12
NBA_API_RESULT_CACHE_MAX_ITEMS = 128
NBA_ENDPOINT_CACHE_MAX_ITEMS = 64
_NBA_API_CACHE: OrderedDict[str, tuple[float, list["NbaApiResult"]]] = OrderedDict()
_ENDPOINT_CACHE: OrderedDict[str, tuple[float, Any]] = OrderedDict()
NbaFetchHandler = Callable[[str, NbaQueryPlan], list[NbaApiResult]]


def maybe_fetch_nba_api(question: str) -> list[NbaApiResult]:
    """Decide si una pregunta necesita datos vivos y ejecuta una llamada concreta."""
    plan = build_nba_query_plan(question)
    if not plan:
        return []
    try:
        return cached_fetch_nba_api_results(question, plan)
    except RagError as exc:
        title = "NBA API no disponible" if "Falta la dependencia" in str(exc) else "Consulta NBA no resuelta"
        return [
            NbaApiResult(
                kind="error",
                title=title,
                summary="La pregunta parecia requerir datos vivos, pero no se pudo resolver con seguridad.",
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
        _NBA_API_CACHE.move_to_end(key)
        return clone_results(cached[1], cache_hit=True)
    if cached:
        _NBA_API_CACHE.pop(key, None)
    results = clone_results(fetch_nba_api_results(question, plan), cache_hit=False)
    cache_set(_NBA_API_CACHE, key, clone_results(results), NBA_API_RESULT_CACHE_MAX_ITEMS)
    return clone_results(results, cache_hit=False)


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
    _ENDPOINT_CACHE.move_to_end(key)
    return value


def endpoint_cache_set(key: str, value: Any) -> Any:
    if NBA_API_CACHE_TTL_SECONDS > 0:
        cache_set(_ENDPOINT_CACHE, key, value, NBA_ENDPOINT_CACHE_MAX_ITEMS)
    return value


def cache_set(cache: OrderedDict[str, tuple[float, Any]], key: str, value: Any, max_items: int) -> None:
    cache[key] = (time.monotonic(), value)
    cache.move_to_end(key)
    while len(cache) > max_items:
        cache.popitem(last=False)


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
    handler = NBA_FETCH_HANDLERS.get(plan.intent)
    if not handler:
        return []
    return handler(question, plan)


def ensure_nba_api_installed() -> None:
    try:
        import nba_api  # noqa: F401
    except ImportError as exc:
        raise RagError(
            "Falta la dependencia nba_api en el Python actual "
            f"({sys.executable}). Activa el entorno del proyecto y reinstala "
            "dependencias con: source .venv/bin/activate && "
            "python -m pip install -r requirements.txt"
        ) from exc


def player_for_stats(question: str, plan: NbaQueryPlan) -> dict[str, Any] | None:
    if plan.player_id is not None:
        return {"id": plan.player_id, "full_name": plan.player_name or "Jugador NBA"}
    if plan.player_name:
        player = lookup_player_by_name(plan.player_name)
        if player and player.get("id") is not None:
            return player
    player = find_player(question)
    if player and player.get("id") is not None:
        return player
    return None


def current_nba_season(today: date | None = None) -> str:
    today = today or date.today()
    start_year = today.year if today.month >= 10 else today.year - 1
    return f"{start_year}-{str(start_year + 1)[-2:]}"


def previous_nba_season(season: str | None = None) -> str:
    base = season or current_nba_season()
    try:
        start_year = int(base.split("-")[0])
        return f"{start_year - 1}-{str(start_year)[-2:]}"
    except (ValueError, IndexError):
        return base


def normalize_query(text: str) -> str:
    return semantic_normalize_query(text)


def wants_recent_games(question: str) -> bool:
    lowered = normalize_query(question)
    return any(term in lowered for term in ("ultimos", "últimos", "reciente", "partidos", "resultados"))


def question_date(question: str) -> date:
    return semantic_question_date(question)


def normalize_playoff_round_label(label: str) -> str:
    return semantic_playoff_round_label(label)


def playoff_round_rank(label: str) -> int:
    return semantic_playoff_round_rank(label)


def fetch_standings(
    question: str,
    season: str | None = None,
    conference: str | None = None,
    rank: int | None = None,
    division: str | None = None,
    team: dict[str, Any] | None = None,
) -> NbaApiResult:
    season = season or current_nba_season()
    records = cached_standings_records(season)
    team = team or find_team(question)
    division = division or find_division(question)
    if team:
        rows = [row for row in records if str(row.get("TeamID")) == str(team["id"])]
        title = f"Clasificación NBA {season}: {team['full_name']}"
    elif division:
        rows = [
            row for row in records if str(row.get("Division")) == division
        ]
        rows = sorted(rows, key=lambda row: int_or_zero(row.get("DivisionRank")))
        if rank:
            rows = [row for row in rows if int_or_zero(row.get("DivisionRank")) == rank]
        title = f"Clasificación NBA {season}: División {division}"
    elif conference:
        rows = [
            row for row in records if str(row.get("Conference")) == conference
        ]
        rows = sorted(rows, key=lambda row: int_or_zero(row.get("PlayoffRank")))
        if rank:
            rows = [row for row in rows if int_or_zero(row.get("PlayoffRank")) == rank]
        else:
            rows = rows[:5]
        title = f"Clasificación NBA {season}: Conferencia {conference}"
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
    fields = ["TeamCity", "TeamName", "Conference", "Division", "DivisionRank", "PlayoffRank", "WINS", "LOSSES", "WinPCT", "HOME", "ROAD", "L10"]
    compact_rows = project_rows(rows, fields)
    return NbaApiResult(
        kind="standings",
        title=title,
        summary=f"Balance y posición de temporada regular {season}.",
        rows=compact_rows,
        fields=fields,
    )


def fetch_playoff_picture(question: str, conference: str | None = None) -> NbaApiResult:
    season = current_nba_season()
    season_id = "2" + season.split("-")[0]
    rows = cached_playoff_picture_records(season_id)

    conference = conference or requested_conference(question)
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
    season: str | None = None,
) -> NbaApiResult:
    season = season or current_nba_season()
    rows = cached_schedule_records(season)
    today = date.today()
    current_season = season == current_nba_season(today)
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
        elif current_season and game_date < today:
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


def fetch_schedule_for_date(
    question: str,
    target_date: date,
    team: dict[str, Any] | None = None,
) -> NbaApiResult:
    season = current_nba_season(target_date)
    rows = cached_schedule_records(season)
    filtered = []
    for row in rows:
        game_date = parse_schedule_date(row.get("gameDate") or row.get("gameDateUTC"))
        if game_date != target_date:
            continue
        if team and str(team["id"]) not in {
            str(row.get("homeTeam_teamId")),
            str(row.get("awayTeam_teamId")),
        }:
            continue
        filtered.append(schedule_row(row, game_date))

    filtered.sort(key=lambda row: str(row.get("estado")))
    title_team = f" de {team['full_name']}" if team else ""
    fields = ["fecha", "visitante", "PTS visitante", "local", "PTS local", "estado", "arena", "etiqueta"]
    return NbaApiResult(
        kind="schedule",
        title=f"Partidos NBA{title_team} - {target_date.isoformat()}",
        summary=f"{len(filtered)} partido(s) encontrados en calendario oficial NBA Stats.",
        rows=project_rows(filtered, fields)[:MAX_ROWS_FOR_PROMPT],
        fields=fields,
    )


def fetch_scoreboard(
    question: str,
    team: dict[str, Any] | None = None,
    target_date: date | None = None,
) -> NbaApiResult:
    target_date = target_date or question_date(question)
    games, lines = cached_scoreboard_records(target_date)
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
    if not rows:
        return fetch_schedule_for_date(question, target_date, team=team)
    title_team = f" de {team['full_name']}" if team else ""
    fields = ["visitante", "PTS visitante", "local", "PTS local", "estado", "arena"]
    return NbaApiResult(
        kind="scoreboard",
        title=f"Partidos NBA{title_team} - {target_date.isoformat()}",
        summary=f"{len(rows)} partido(s) encontrados para la fecha consultada.",
        rows=rows[:MAX_ROWS_FOR_PROMPT],
        fields=fields,
    )


def fetch_player_stats(player: dict[str, Any], season: str | None = None) -> NbaApiResult:
    rows = cached_player_career_records(int(player["id"]))
    selected_season = season or current_nba_season()
    selected = [row for row in rows if row.get("SEASON_ID") == selected_season]
    if not selected and rows and season is None:
        selected = [rows[-1]]
    fields = ["SEASON_ID", "TEAM_ABBREVIATION", "GP", "MIN", "PTS", "REB", "AST", "STL", "BLK", "FG_PCT", "FG3_PCT", "FT_PCT"]
    return NbaApiResult(
        kind="player_stats",
        title=f"Estadísticas de {player['full_name']}",
        summary=f"Fila de temporada regular {selected_season} en NBA Stats.",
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


def fetch_mvp_candidates(stat: str = "EFF", season: str | None = None) -> NbaApiResult:
    season = season or current_nba_season()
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


def fetch_league_leaders(
    stat: str = "PTS",
    season: str | None = None,
    rank: int | None = None,
    limit: int | None = None,
) -> NbaApiResult:
    season = season or current_nba_season()
    rows = cached_league_leaders_records(season, stat or "PTS")
    if rank:
        rows = [row for row in rows if int_or_zero(row.get("RANK")) == rank]
    elif limit:
        rows = rows[:limit]
    else:
        rows = rows[:8]
    fields = ["RANK", "PLAYER", "TEAM", "GP", "MIN", "PTS", "REB", "AST", "STL", "BLK", "FG_PCT", "FG3_PCT", "FT_PCT"]
    return NbaApiResult(
        kind="league_leaders",
        title=f"Líderes NBA {season} - {stat_label(stat)}",
        summary=f"Ranking de jugadores por {stat_label(stat)} en temporada regular.",
        rows=project_rows(rows, fields),
        fields=fields,
    )


def fetch_league_average(stat: str = "PTS", season: str | None = None) -> NbaApiResult:
    season = season or current_nba_season()
    records = cached_team_stats_records(season)
    row = league_average_row(records, stat, season)
    fields = ["SEASON", "STAT", "VALUE", "TEAMS", "METHOD"]
    return NbaApiResult(
        kind="league_average",
        title=f"Promedio NBA {season} - {stat_label(stat)}",
        summary="Agregado de equipos de temporada regular según NBA Stats.",
        rows=[row] if row else [],
        fields=fields,
    )


def fetch_nba_champion(season: str | None = None) -> NbaApiResult:
    season = season or current_nba_season()
    finals_rows = nba_finals_rows(season)
    wins: dict[str, int] = {}
    teams: set[str] = set()
    for row in finals_rows:
        away = f"{row.get('awayTeam_teamCity', '')} {row.get('awayTeam_teamName', '')}".strip()
        home = f"{row.get('homeTeam_teamCity', '')} {row.get('homeTeam_teamName', '')}".strip()
        away_pts = int_or_zero(row.get("awayTeam_score"))
        home_pts = int_or_zero(row.get("homeTeam_score"))
        if not away or not home or not away_pts or not home_pts:
            continue
        teams.update({away, home})
        winner = away if away_pts > home_pts else home
        wins[winner] = wins.get(winner, 0) + 1

    fields = ["SEASON", "CHAMPION", "RUNNER_UP", "SERIES", "GAMES"]
    if not wins:
        return NbaApiResult(
            kind="champion",
            title=f"Campeón NBA {season}",
            summary="No se encontraron finales NBA completadas para la temporada consultada.",
            rows=[],
            fields=fields,
        )

    champion, champion_wins = sorted(wins.items(), key=lambda item: item[1], reverse=True)[0]
    runner_up = next((team for team in teams if team != champion), "")
    runner_wins = wins.get(runner_up, 0)
    return NbaApiResult(
        kind="champion",
        title=f"Campeón NBA {season}",
        summary="Ganador de las NBA Finals calculado desde el calendario/resultados de NBA Stats.",
        rows=[
            {
                "SEASON": season,
                "CHAMPION": champion,
                "RUNNER_UP": runner_up,
                "SERIES": f"{champion_wins}-{runner_wins}",
                "GAMES": len(finals_rows),
            }
        ],
        fields=fields,
    )


def nba_finals_rows(season: str) -> list[dict[str, Any]]:
    rows = cached_schedule_records(season)
    finals = []
    for row in rows:
        label_text = " ".join(
            str(row.get(field, ""))
            for field in ("gameLabel", "gameSubLabel", "seriesText")
        )
        if normalize_playoff_round_label(label_text) == "NBA Finals":
            finals.append(row)
    finals.sort(key=lambda row: str(row.get("gameDate") or row.get("gameDateUTC")))
    return finals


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


def required_team(question: str, message: str) -> dict[str, Any]:
    team = find_team(question)
    if not team:
        raise RagError(message)
    return team


def team_from_plan(plan: NbaQueryPlan, question: str, message: str) -> dict[str, Any]:
    """Reutiliza la entidad validada por el planner y evita una segunda inferencia."""
    if plan.team_id is not None:
        return {"id": plan.team_id, "full_name": plan.team_name or "Equipo NBA"}
    return required_team(question, message)


def handle_standings(question: str, plan: NbaQueryPlan) -> list[NbaApiResult]:
    team = team_from_plan(plan, question, "") if plan.team_id is not None else None
    return [fetch_standings(question, season=plan.season, conference=plan.conference, rank=plan.rank, division=plan.division, team=team)]


def handle_mvp_candidates(question: str, plan: NbaQueryPlan) -> list[NbaApiResult]:
    return [fetch_mvp_candidates(plan.stat or "EFF", season=plan.season)]


def handle_league_leaders(question: str, plan: NbaQueryPlan) -> list[NbaApiResult]:
    return [fetch_league_leaders(plan.stat or "PTS", season=plan.season, rank=plan.rank, limit=plan.limit)]


def handle_league_average(question: str, plan: NbaQueryPlan) -> list[NbaApiResult]:
    return [fetch_league_average(plan.stat or "PTS", season=plan.season)]


def handle_champion(question: str, plan: NbaQueryPlan) -> list[NbaApiResult]:
    return [fetch_nba_champion(plan.season)]


def handle_playoff_picture(question: str, plan: NbaQueryPlan) -> list[NbaApiResult]:
    return [fetch_playoff_picture(question, conference=plan.conference)]


def handle_playoff_team_path(question: str, plan: NbaQueryPlan) -> list[NbaApiResult]:
    team = team_from_plan(plan, question, "Para consultar una ronda de playoffs necesito reconocer un equipo.")
    return [fetch_team_playoff_path(team)]


def handle_playoff_schedule(question: str, plan: NbaQueryPlan) -> list[NbaApiResult]:
    return [fetch_schedule(question, playoffs_only=True)]


def handle_schedule(question: str, plan: NbaQueryPlan) -> list[NbaApiResult]:
    team = team_from_plan(plan, question, "") if plan.team_id is not None else None
    if plan.target_date:
        return [fetch_schedule_for_date(question, plan.target_date, team=team)]
    return [fetch_schedule(question, team=team, season=plan.season)]


def handle_scoreboard(question: str, plan: NbaQueryPlan) -> list[NbaApiResult]:
    team = team_from_plan(plan, question, "") if plan.team_id is not None else None
    return [fetch_scoreboard(question, team, target_date=plan.target_date)]


def handle_roster(question: str, plan: NbaQueryPlan) -> list[NbaApiResult]:
    team = team_from_plan(plan, question, "Para consultar roster necesito que la pregunta mencione un equipo.")
    return [fetch_roster(team)]


def handle_player_stats(question: str, plan: NbaQueryPlan) -> list[NbaApiResult]:
    player = player_for_stats(question, plan)
    if not player:
        raise RagError("Para consultar estadísticas de jugador necesito resolver un jugador NBA con ID.")
    return [fetch_player_stats(player, season=plan.season)]


def handle_team_games(question: str, plan: NbaQueryPlan) -> list[NbaApiResult]:
    team = team_from_plan(plan, question, "Para consultar partidos recientes necesito reconocer una franquicia NBA.")
    return [fetch_team_game_log(team)]


def handle_team_stats(question: str, plan: NbaQueryPlan) -> list[NbaApiResult]:
    team = team_from_plan(plan, question, "Para consultar estadísticas de equipo necesito reconocer una franquicia NBA.")
    if wants_recent_games(question):
        return [fetch_team_game_log(team)]
    return [fetch_team_stats(team)]


NBA_FETCH_HANDLERS: dict[str, NbaFetchHandler] = {
    "standings": handle_standings,
    "mvp_candidates": handle_mvp_candidates,
    "league_leaders": handle_league_leaders,
    "league_average": handle_league_average,
    "champion": handle_champion,
    "playoff_picture": handle_playoff_picture,
    "playoff_team_path": handle_playoff_team_path,
    "playoff_schedule": handle_playoff_schedule,
    "schedule": handle_schedule,
    "scoreboard": handle_scoreboard,
    "roster": handle_roster,
    "player_stats": handle_player_stats,
    "team_games": handle_team_games,
    "team_stats": handle_team_stats,
}

UNREGISTERED_FETCH_HANDLERS = set(NBA_FETCH_HANDLERS) - set(NBA_INTENT_SPECS)
if UNREGISTERED_FETCH_HANDLERS:
    raise RuntimeError(f"Handlers NBA sin spec declarativa: {sorted(UNREGISTERED_FETCH_HANDLERS)}")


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
    stat = stat if stat in {"PTS", "REB", "AST", "STL", "BLK", "EFF", "FG_PCT", "FG3_PCT", "FT_PCT"} else "EFF"
    key = f"league_leaders:{season}:per_game:{stat}"
    cached = endpoint_cache_get(key)
    if cached is not None:
        return [dict(row) for row in cached]

    records: list[dict[str, Any]] = []
    try:
        from nba_api.stats.endpoints import leaguedashplayerstats

        endpoint = leaguedashplayerstats.LeagueDashPlayerStats(
            season=season,
            per_mode_detailed="PerGame",
            timeout=NBA_API_TIMEOUT_SECONDS,
        )
        df = endpoint.get_data_frames()[0]
        if not df.empty and stat in df.columns:
            sorted_df = df.sort_values(by=stat, ascending=False).reset_index(drop=True)
            sorted_df["RANK"] = sorted_df.index + 1
            if "PLAYER_NAME" in sorted_df.columns and "PLAYER" not in sorted_df.columns:
                sorted_df["PLAYER"] = sorted_df["PLAYER_NAME"]
            if "TEAM_ABBREVIATION" in sorted_df.columns and "TEAM" not in sorted_df.columns:
                sorted_df["TEAM"] = sorted_df["TEAM_ABBREVIATION"]
            records = dataframe_records(sorted_df)
    except Exception:
        records = []

    if not records:
        try:
            from nba_api.stats.endpoints import leagueleaders

            endpoint = leagueleaders.LeagueLeaders(
                season=season,
                per_mode48="PerGame",
                stat_category_abbreviation=stat,
                timeout=NBA_API_TIMEOUT_SECONDS,
            )
            records = dataframe_records(endpoint.get_data_frames()[0])
        except Exception:
            records = []

    if not records and season == current_nba_season():
        prev_season = previous_nba_season(season)
        if prev_season != season:
            records = cached_league_leaders_records(prev_season, stat)

    endpoint_cache_set(key, [dict(row) for row in records])
    return records


def league_average_row(records: list[dict[str, Any]], stat: str, season: str) -> dict[str, Any] | None:
    if not records:
        return None
    percentage_components = {
        "FG_PCT": ("FGM", "FGA"),
        "FG3_PCT": ("FG3M", "FG3A"),
        "FT_PCT": ("FTM", "FTA"),
    }
    if stat in percentage_components:
        made_field, attempt_field = percentage_components[stat]
        made = sum(float_or_zero(row.get(made_field)) for row in records)
        attempts = sum(float_or_zero(row.get(attempt_field)) for row in records)
        value = round(made / attempts, 3) if attempts else 0
        method = f"{made_field}/{attempt_field} agregado de todos los equipos"
    else:
        values = [float_or_zero(row.get(stat)) for row in records if row.get(stat) not in (None, "")]
        value = round(sum(values) / len(values), 3) if values else 0
        method = "media simple de equipos"
    return {
        "SEASON": season,
        "STAT": stat_label(stat),
        "VALUE": value,
        "TEAMS": len(records),
        "METHOD": method,
    }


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


def cached_scoreboard_records(target_date: date) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    key = f"scoreboard:{target_date.isoformat()}"
    cached = endpoint_cache_get(key)
    if cached is not None:
        games, lines = cached
        return [dict(row) for row in games], [dict(row) for row in lines]
    from nba_api.stats.endpoints import scoreboardv2

    endpoint = scoreboardv2.ScoreboardV2(
        game_date=target_date.strftime("%m/%d/%Y"),
        league_id="00",
        day_offset=0,
        timeout=NBA_API_TIMEOUT_SECONDS,
    )
    frames = endpoint.get_data_frames()
    games = dataframe_records(frames[0]) if frames else []
    lines = dataframe_records(frames[1]) if len(frames) > 1 else []
    endpoint_cache_set(key, ([dict(row) for row in games], [dict(row) for row in lines]))
    return games, lines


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
    if isinstance(value, datetime):
        return value.date()
    if isinstance(value, date):
        return value
    if hasattr(value, "to_pydatetime"):
        try:
            return value.to_pydatetime().date()
        except (TypeError, ValueError, AttributeError):
            pass
    text = str(value or "").strip()
    if not text:
        return None
    normalized = text.replace("Z", "+00:00")
    try:
        return datetime.fromisoformat(normalized).date()
    except ValueError:
        pass
    for fmt in ("%m/%d/%Y %H:%M:%S", "%m/%d/%Y", "%Y-%m-%d"):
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
        number = float(value)
        if math.isnan(number) or math.isinf(number):
            return 0
        return int(number)
    except (TypeError, ValueError):
        return 0


def float_or_zero(value: Any) -> float:
    try:
        number = float(value)
        if math.isnan(number) or math.isinf(number):
            return 0.0
        return number
    except (TypeError, ValueError):
        return 0.0


def stat_label(stat: str) -> str:
    labels = {
        "PTS": "puntos por partido",
        "REB": "rebotes por partido",
        "AST": "asistencias por partido",
        "STL": "robos por partido",
        "BLK": "tapones por partido",
        "EFF": "eficiencia",
        "FG_PCT": "porcentaje de tiro",
        "FG3_PCT": "porcentaje de triples",
        "FT_PCT": "porcentaje de tiros libres",
    }
    return labels.get(stat, stat)


def team_label(row: dict[str, Any]) -> str:
    city = str(row.get("TEAM_CITY_NAME", "") or "").strip()
    name = str(row.get("TEAM_NAME", "") or "").strip()
    abbreviation = str(row.get("TEAM_ABBREVIATION", "") or "").strip()
    if city or name:
        return f"{city} {name}".strip()
    return abbreviation
