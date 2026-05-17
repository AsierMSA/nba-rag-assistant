"""Registro declarativo de intents NBA y su endpoint asociado."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class NbaIntentSpec:
    intent: str
    category: str
    endpoint: str
    requires: tuple[str, ...] = ()
    description: str = ""


NBA_INTENT_SPECS: dict[str, NbaIntentSpec] = {
    "standings": NbaIntentSpec(
        intent="standings",
        category="team",
        endpoint="LeagueStandingsV3",
        description="Clasificacion, balance, conferencia y rank de temporada regular.",
    ),
    "mvp_candidates": NbaIntentSpec(
        intent="mvp_candidates",
        category="league",
        endpoint="LeagueLeaders",
        description="Proxy de candidatos MVP por eficiencia/produccion.",
    ),
    "league_leaders": NbaIntentSpec(
        intent="league_leaders",
        category="league",
        endpoint="LeagueLeaders",
        description="Lideres de liga por estadistica.",
    ),
    "league_average": NbaIntentSpec(
        intent="league_average",
        category="league",
        endpoint="LeagueDashTeamStats",
        description="Promedio agregado de liga por estadistica.",
    ),
    "champion": NbaIntentSpec(
        intent="champion",
        category="playoffs",
        endpoint="ScheduleLeagueV2",
        description="Campeon NBA calculado desde resultados de Finals.",
    ),
    "playoff_picture": NbaIntentSpec(
        intent="playoff_picture",
        category="playoffs",
        endpoint="PlayoffPicture",
        description="Playoff picture y equipos clasificados.",
    ),
    "playoff_team_path": NbaIntentSpec(
        intent="playoff_team_path",
        category="playoffs",
        endpoint="ScheduleLeagueV2",
        requires=("team",),
        description="Rondas de playoffs alcanzadas por un equipo.",
    ),
    "playoff_schedule": NbaIntentSpec(
        intent="playoff_schedule",
        category="schedule",
        endpoint="ScheduleLeagueV2",
        description="Inicio/calendario de playoffs.",
    ),
    "schedule": NbaIntentSpec(
        intent="schedule",
        category="schedule",
        endpoint="ScheduleLeagueV2",
        description="Proximos partidos.",
    ),
    "scoreboard": NbaIntentSpec(
        intent="scoreboard",
        category="schedule",
        endpoint="ScoreboardV2",
        description="Resultados de una fecha.",
    ),
    "roster": NbaIntentSpec(
        intent="roster",
        category="team",
        endpoint="CommonTeamRoster",
        requires=("team",),
        description="Plantilla de equipo.",
    ),
    "player_stats": NbaIntentSpec(
        intent="player_stats",
        category="player",
        endpoint="PlayerCareerStats",
        requires=("player",),
        description="Estadisticas de jugador por temporada.",
    ),
    "team_games": NbaIntentSpec(
        intent="team_games",
        category="team",
        endpoint="TeamGameLog",
        requires=("team",),
        description="Ultimos partidos de un equipo.",
    ),
    "team_stats": NbaIntentSpec(
        intent="team_stats",
        category="team",
        endpoint="LeagueDashTeamStats",
        requires=("team",),
        description="Promedios de equipo.",
    ),
}


def registered_intents() -> set[str]:
    return set(NBA_INTENT_SPECS)
