"""Respuestas deterministas para resultados de NBA Stats."""

from __future__ import annotations

from typing import Any

from .nba_models import NbaApiResult
from .nba_semantics import (
    normalize_query,
    playoff_round_rank,
    strip_accents,
)


def deterministic_api_answer(question: str, results: list[NbaApiResult]) -> str | None:
    if len(results) != 1 or results[0].error:
        return None
    result = results[0]
    if result.kind == "player_stats":
        return player_stats_answer(question, result)
    if result.kind == "mvp_candidates":
        return mvp_candidates_answer(result)
    if result.kind == "league_leaders":
        return league_leaders_answer(result)
    if result.kind == "league_average":
        return league_average_answer(result)
    if result.kind == "champion":
        return champion_answer(result)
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
        return team_stats_answer(question, result)
    return None


def player_stats_answer(question: str, result: NbaApiResult) -> str | None:
    if not result.rows:
        return "No he encontrado estadísticas de temporada para esa consulta. [NBA API 1]"
    row = result.rows[0]
    player_name = result.title.removeprefix("Estadísticas de ").strip()
    lowered = normalize_query(question)
    stat_map = (
        ("puntos", "PTS", "puntos por partido"),
        ("points", "PTS", "puntos por partido"),
        ("ppg", "PTS", "puntos por partido"),
        ("rebotes", "REB", "rebotes por partido"),
        ("rebounds", "REB", "rebotes por partido"),
        ("asistencias", "AST", "asistencias por partido"),
        ("assists", "AST", "asistencias por partido"),
        ("robos", "STL", "robos por partido"),
        ("steals", "STL", "robos por partido"),
        ("tapones", "BLK", "tapones por partido"),
        ("bloqueos", "BLK", "tapones por partido"),
        ("blocks", "BLK", "tapones por partido"),
        ("porcentaje de triples", "FG3_PCT", "de acierto en triples"),
        ("3pt", "FG3_PCT", "de acierto en triples"),
        ("tiros libres", "FT_PCT", "de acierto en tiros libres"),
        ("free throw", "FT_PCT", "de acierto en tiros libres"),
        ("porcentaje de tiro", "FG_PCT", "de acierto en tiros de campo"),
        ("field goal", "FG_PCT", "de acierto en tiros de campo"),
    )
    for token, field, label in stat_map:
        if token in lowered and row.get(field) not in (None, ""):
            return f"{player_name} tiene {display_stat(row[field], field)} {label} en {row.get('SEASON_ID', 'la temporada consultada')}. [NBA API 1]"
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


def league_leaders_answer(result: NbaApiResult) -> str:
    if not result.rows:
        return "No he encontrado líderes de liga para esa estadística. [NBA API 1]"
    top = result.rows[0]
    stat_text = result.title.split(" - ", 1)[-1].strip()
    if len(result.rows) == 1:
        return (
            f"El líder NBA en {stat_text} es {top.get('PLAYER')} ({top.get('TEAM')}) "
            f"con {stat_value(top, stat_text)}. [NBA API 1]"
        )
    players = [
        f"{row.get('RANK')}. {row.get('PLAYER')} ({row.get('TEAM')}, {stat_value(row, stat_text)})"
        for row in result.rows[:5]
    ]
    return (
        f"El líder NBA en {stat_text} es {top.get('PLAYER')} ({top.get('TEAM')}) "
        f"con {stat_value(top, stat_text)}. Top 5: "
        + "; ".join(players)
        + ". [NBA API 1]"
    )


def league_average_answer(result: NbaApiResult) -> str:
    if not result.rows:
        return "No he encontrado un promedio de liga para esa estadística. [NBA API 1]"
    row = result.rows[0]
    return (
        f"El promedio NBA de {row.get('STAT')} es {row.get('VALUE')} en {row.get('SEASON')} "
        f"({row.get('METHOD')}, {row.get('TEAMS')} equipos). [NBA API 1]"
    )


def champion_answer(result: NbaApiResult) -> str:
    if not result.rows:
        return "No he encontrado campeón NBA para esa temporada en NBA Stats. [NBA API 1]"
    row = result.rows[0]
    detail = ""
    if row.get("RUNNER_UP"):
        detail = f"; ganó la final {row.get('SERIES')} contra {row.get('RUNNER_UP')}"
    return f"El campeón NBA de la temporada {row.get('SEASON')} fue {row.get('CHAMPION')}{detail}. [NBA API 1]"


def stat_value(row: dict[str, Any], stat_text: str) -> Any:
    if "rebotes" in stat_text:
        return row.get("REB")
    if "asistencias" in stat_text:
        return row.get("AST")
    if "robos" in stat_text:
        return row.get("STL")
    if "tapones" in stat_text:
        return row.get("BLK")
    if "triples" in stat_text:
        return row.get("FG3_PCT")
    if "tiro" in stat_text:
        return row.get("FG_PCT")
    if "libres" in stat_text:
        return row.get("FT_PCT")
    if "eficiencia" in stat_text:
        return row.get("EFF")
    return row.get("PTS")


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
        rank_field = "DivisionRank" if any(row.get("Division") for row in result.rows) and "division" in lowered else "PlayoffRank"
        teams = [
            f"{row.get('Division') or row.get('Conference')} {row.get(rank_field)}. {row.get('TeamCity')} {row.get('TeamName')} ({row.get('WINS')}-{row.get('LOSSES')})"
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

    reached_rounds = sorted(round_rows, key=playoff_round_rank)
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
    games = []
    for row in result.rows[:6]:
        away_score = row.get("PTS visitante", "")
        home_score = row.get("PTS local", "")
        if away_score != "" or home_score != "":
            game = f"{row.get('visitante')} {away_score} - {row.get('local')} {home_score}"
        else:
            game = f"{row.get('visitante')} vs {row.get('local')}"
        status = str(row.get("estado") or "").strip()
        games.append(f"{game} ({status})" if status else game)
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


def team_stats_answer(question: str, result: NbaApiResult) -> str | None:
    if not result.rows:
        return "No he encontrado estadísticas para ese equipo. [NBA API 1]"
    row = result.rows[0]
    if result.kind == "team_games":
        games = [
            f"{item.get('GAME_DATE')} {item.get('MATCHUP')}: {item.get('WL')}, {item.get('PTS')} puntos"
            for item in result.rows[:5]
        ]
        return "Últimos partidos: " + "; ".join(games) + ". [NBA API 1]"
    lowered = normalize_query(question)
    requested_stats = (
        (("puntos", "points", "ppg"), "PTS", "puntos por partido"),
        (("rebotes", "rebounds"), "REB", "rebotes por partido"),
        (("asistencias", "assists"), "AST", "asistencias por partido"),
        (("robos", "steals"), "STL", "robos por partido"),
        (("tapones", "bloqueos", "blocks"), "BLK", "tapones por partido"),
        (("triples", "3pt"), "FG3_PCT", "de acierto en triples"),
    )
    for tokens, field, label in requested_stats:
        if any(token in lowered for token in tokens) and row.get(field) not in (None, ""):
            return f"{row.get('TEAM_NAME')} promedia {display_stat(row[field], field)} {label}. [NBA API 1]"
    return (
        f"{row.get('TEAM_NAME')} promedia {row.get('PTS')} puntos, {row.get('REB')} rebotes "
        f"y {row.get('AST')} asistencias por partido; balance {row.get('W')}-{row.get('L')}. [NBA API 1]"
    )


def display_stat(value: Any, field: str) -> str:
    if field.endswith("_PCT"):
        try:
            return f"{float(value) * 100:.1f}%"
        except (TypeError, ValueError):
            pass
    return str(value)


def asks_team_record(question: str) -> bool:
    lowered = normalize_query(question)
    return any(term in lowered for term in ("ganado", "ganados", "ganan", "victoria", "victorias", "wins", "record", "balance"))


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


def int_or_zero(value: Any) -> int:
    try:
        return int(value)
    except (TypeError, ValueError):
        return 0
