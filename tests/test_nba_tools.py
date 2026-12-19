from __future__ import annotations

import sys
import unittest
from datetime import date, datetime
from pathlib import Path
from unittest.mock import patch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from ragcore.nba_tools import (  # noqa: E402
    NbaApiResult,
    build_nba_query_plan,
    clone_results,
    current_nba_season,
    detect_nba_api_intent,
    deterministic_api_answer,
    fetch_scoreboard,
    handle_schedule,
    find_player,
    find_team,
    float_or_zero,
    int_or_zero,
    maybe_fetch_nba_api,
    nba_api_results_to_prompt,
    nba_api_results_to_dict,
    parse_schedule_date,
)
from ragcore.nba_semantics import parse_question_date  # noqa: E402


class NbaToolsTests(unittest.TestCase):
    def test_current_nba_season_uses_october_boundary(self) -> None:
        self.assertEqual(current_nba_season(date(2026, 5, 3)), "2025-26")
        self.assertEqual(current_nba_season(date(2026, 10, 1)), "2026-27")

    def test_schedule_date_parser_accepts_nba_and_iso_formats(self) -> None:
        self.assertEqual(parse_schedule_date("05/17/2026 19:30:00"), date(2026, 5, 17))
        self.assertEqual(parse_schedule_date("2026-05-17T23:30:00Z"), date(2026, 5, 17))
        self.assertEqual(parse_schedule_date("2026-05-17T23:30:00+00:00"), date(2026, 5, 17))
        self.assertEqual(parse_schedule_date("2026-05-17"), date(2026, 5, 17))
        self.assertEqual(parse_schedule_date(datetime(2026, 5, 17, 21, 0)), date(2026, 5, 17))
        self.assertIsNone(parse_schedule_date("no es fecha"))

    def test_question_date_parser_supports_spanish_english_and_iso(self) -> None:
        today = date(2026, 7, 10)
        self.assertEqual(parse_question_date("partidos tomorrow", today), date(2026, 7, 11))
        self.assertEqual(parse_question_date("partidos el 17/05/2026", today), date(2026, 5, 17))
        self.assertEqual(parse_question_date("games 2026-05-17", today), date(2026, 5, 17))
        self.assertIsNone(parse_question_date("partidos el 35/19/2026", today))

    def test_numeric_helpers_handle_float_strings_and_nan(self) -> None:
        self.assertEqual(int_or_zero("3.0"), 3)
        self.assertEqual(int_or_zero(float("nan")), 0)
        self.assertEqual(float_or_zero("12.5"), 12.5)
        self.assertEqual(float_or_zero(float("inf")), 0.0)

    def test_scoreboard_builds_rows_from_cached_records(self) -> None:
        games = [
            {
                "GAME_ID": "001",
                "VISITOR_TEAM_ID": 1610612738,
                "HOME_TEAM_ID": 1610612747,
                "GAME_STATUS_TEXT": "Final",
                "ARENA_NAME": "Crypto.com Arena",
            }
        ]
        lines = [
            {
                "GAME_ID": "001",
                "TEAM_ID": 1610612738,
                "TEAM_CITY_NAME": "Boston",
                "TEAM_NAME": "Celtics",
                "PTS": 109,
            },
            {
                "GAME_ID": "001",
                "TEAM_ID": 1610612747,
                "TEAM_CITY_NAME": "Los Angeles",
                "TEAM_NAME": "Lakers",
                "PTS": 104,
            },
        ]

        with patch("ragcore.nba_tools.cached_scoreboard_records", return_value=(games, lines)):
            result = fetch_scoreboard(
                "Resultados Lakers hoy",
                team={"id": 1610612747, "full_name": "Los Angeles Lakers"},
                target_date=date(2026, 5, 17),
            )

        self.assertEqual(result.rows[0]["visitante"], "Boston Celtics")
        self.assertEqual(result.rows[0]["local"], "Los Angeles Lakers")
        self.assertEqual(result.rows[0]["PTS local"], 104)

    def test_detect_intent_separates_live_stats_from_rules(self) -> None:
        self.assertEqual(detect_nba_api_intent("clasificacion NBA actual"), "standings")
        self.assertEqual(
            detect_nba_api_intent("ultimos partidos de Lakers"),
            "team_games",
        )
        self.assertEqual(
            detect_nba_api_intent("partidos de hoy Lakers"),
            "scoreboard",
        )
        self.assertEqual(
            detect_nba_api_intent("Cuantos puntos por partido tiene Austin Reaves?"),
            "player_stats",
        )
        self.assertEqual(
            detect_nba_api_intent("Cuantos puntos por partido tiene Luka Doncic?"),
            "player_stats",
        )
        self.assertEqual(
            detect_nba_api_intent("estadisticas de Jalen Brunson"),
            "player_stats",
        )
        self.assertEqual(
            detect_nba_api_intent("Cuantos partidos han ganado los Lakers?"),
            "standings",
        )
        self.assertEqual(
            detect_nba_api_intent("Qué equipos se han clasificado a los playoffs de la costa este?"),
            "playoff_picture",
        )
        self.assertEqual(
            detect_nba_api_intent("Quien es el ala pivot actual de los Celtics?"),
            "roster",
        )
        self.assertEqual(
            detect_nba_api_intent("Cuando juegan los Lakers?"),
            "schedule",
        )
        self.assertEqual(
            detect_nba_api_intent("Cuando empiezan los playoffs de esta temporada??"),
            "playoff_schedule",
        )
        self.assertEqual(
            detect_nba_api_intent("Se han clasificado los Lakers para finales de conferencia?"),
            "playoff_team_path",
        )
        self.assertEqual(
            detect_nba_api_intent("Quien es el MVP actual de la NBA?"),
            "mvp_candidates",
        )
        self.assertEqual(
            detect_nba_api_intent("Quien es el jugador con más rebotes por partido?"),
            "league_leaders",
        )
        self.assertEqual(
            detect_nba_api_intent("Cual es el promedio de acierto en triples?"),
            "league_average",
        )
        self.assertEqual(
            detect_nba_api_intent("Ok y q equipo ganó la liga en el 2019?"),
            "champion",
        )
        self.assertEqual(
            detect_nba_api_intent("Como han quedado los Lakers en sus ultimos partidos?"),
            "team_games",
        )
        self.assertIsNone(
            detect_nba_api_intent("Que es una violacion de pasos segun las reglas?")
        )
        self.assertEqual(detect_nba_api_intent("What is the Celtics next game?"), "schedule")
        self.assertIsNone(detect_nba_api_intent("Explica la historia de los Lakers"))
        self.assertIsNone(detect_nba_api_intent("Que es un base en baloncesto?"))
        self.assertIsNone(detect_nba_api_intent("Roster actual de la NBA"))
        self.assertIsNone(
            detect_nba_api_intent(
                "Que medidas tiene la NBA para evitar que los equipos consigan demasiado poder baloncestistico?"
            )
        )

    def test_schedule_handler_uses_validated_plan_instead_of_resolving_again(self) -> None:
        plan = build_nba_query_plan("Cuando juegan los Lakers?")
        self.assertIsNotNone(plan)
        assert plan is not None
        with (
            patch("ragcore.nba_tools.find_team", return_value=None),
            patch("ragcore.nba_tools.fetch_schedule") as fetch_schedule_mock,
        ):
            fetch_schedule_mock.return_value = NbaApiResult(
                kind="schedule", title="x", summary="x", rows=[], fields=[]
            )
            handle_schedule("texto reformulado sin alias", plan)

        called_team = fetch_schedule_mock.call_args.kwargs["team"]
        self.assertEqual(called_team["id"], 1610612747)
        self.assertEqual(called_team["full_name"], "Los Angeles Lakers")

    def test_missing_nba_api_dependency_does_not_break_policy_questions(self) -> None:
        self.assertEqual(
            maybe_fetch_nba_api(
                "Que medidas tiene la NBA para evitar que los equipos consigan demasiado poder baloncestistico?"
            ),
            [],
        )

    def test_semantic_query_plan_extracts_entities_and_round(self) -> None:
        plan = build_nba_query_plan("Se han clasificado los Lakers para finales de conferencia?")

        self.assertIsNotNone(plan)
        assert plan is not None
        self.assertEqual(plan.intent, "playoff_team_path")
        self.assertEqual(plan.team_name, "Los Angeles Lakers")
        self.assertEqual(plan.playoff_round, "Conference Finals")

    def test_semantic_query_plan_extracts_standings_rank_and_season(self) -> None:
        plan = build_nba_query_plan("Que equipo quedó segundo en la temporada 24 en este?")

        self.assertIsNotNone(plan)
        assert plan is not None
        self.assertEqual(plan.intent, "standings")
        self.assertEqual(plan.conference, "East")
        self.assertEqual(plan.season, "2023-24")
        self.assertEqual(plan.rank, 2)

    def test_semantic_query_plan_extracts_league_leader_stat(self) -> None:
        plan = build_nba_query_plan("Quien es el jugador con más rebotes por partido?")

        self.assertIsNotNone(plan)
        assert plan is not None
        self.assertEqual(plan.intent, "league_leaders")
        self.assertEqual(plan.stat, "REB")

    def test_semantic_query_plan_extracts_league_average_percentage(self) -> None:
        plan = build_nba_query_plan("Cual es el promedio de acierto en triples?")

        self.assertIsNotNone(plan)
        assert plan is not None
        self.assertEqual(plan.intent, "league_average")
        self.assertEqual(plan.stat, "FG3_PCT")

    def test_semantic_query_plan_extracts_player_stats_season_from_year(self) -> None:
        players = (
            {"id": 201939, "full_name": "Stephen Curry", "is_active": True},
        )

        with patch("ragcore.nba_entities.active_players", return_value=players):
            plan = build_nba_query_plan("Stats de Curry en 2024")

        self.assertIsNotNone(plan)
        assert plan is not None
        self.assertEqual(plan.intent, "player_stats")
        self.assertEqual(plan.player_name, "Stephen Curry")
        self.assertEqual(plan.season, "2023-24")

    def test_semantic_query_plan_extracts_champion_season_from_year(self) -> None:
        plan = build_nba_query_plan("Ok y q equipo ganó la liga en el 2019?")

        self.assertIsNotNone(plan)
        assert plan is not None
        self.assertEqual(plan.intent, "champion")
        self.assertEqual(plan.season, "2018-19")

    def test_team_detection_does_not_treat_spanish_por_as_portland(self) -> None:
        self.assertIsNone(find_team("Cuantos puntos por partido tiene Austin Reaves?"))

    def test_player_name_candidate_handles_unbundled_full_names(self) -> None:
        with (
            patch("ragcore.nba_entities.active_players", return_value=()),
            patch("ragcore.nba_entities.all_players", return_value=()),
        ):
            player = find_player("estadisticas de Jalen Brunson")

        self.assertIsNotNone(player)
        assert player is not None
        self.assertEqual(player["full_name"], "Jalen Brunson")
        self.assertIsNone(player["id"])

    def test_player_resolver_uses_static_player_list_for_last_name_queries(self) -> None:
        players = (
            {"id": 1628973, "full_name": "Jalen Brunson", "is_active": True},
            {"id": 203999, "full_name": "Nikola Jokic", "is_active": True},
        )

        with patch("ragcore.nba_entities.active_players", return_value=players):
            player = find_player("puntos por partido de Brunson")

        self.assertIsNotNone(player)
        assert player is not None
        self.assertEqual(player["id"], 1628973)
        self.assertEqual(player["full_name"], "Jalen Brunson")

    def test_api_results_are_formatted_for_prompt(self) -> None:
        prompt_context = nba_api_results_to_prompt(
            [
                NbaApiResult(
                    kind="team_stats",
                    title="Estadísticas de Los Angeles Lakers 2025-26",
                    summary="Promedios por partido.",
                    fields=["TEAM_NAME", "PTS", "REB"],
                    rows=[{"TEAM_NAME": "Lakers", "PTS": 113.2, "REB": 42.1}],
                )
            ]
        )

        self.assertIn("[NBA API 1]", prompt_context)
        self.assertIn("TEAM_NAME: Lakers", prompt_context)
        self.assertIn("PTS: 113.2", prompt_context)
        self.assertIn("Cache: no", prompt_context)

    def test_cache_flag_is_cloned_and_serialized(self) -> None:
        original = [
            NbaApiResult(
                kind="standings",
                title="Clasificación NBA",
                summary="Balance.",
                fields=["TEAM", "WINS"],
                rows=[{"TEAM": "Lakers", "WINS": 53}],
            )
        ]

        cloned = clone_results(original, cache_hit=True)
        payload = nba_api_results_to_dict(cloned)

        self.assertTrue(cloned[0].cache_hit)
        self.assertTrue(payload[0]["cache_hit"])
        self.assertIsNot(cloned[0].rows, original[0].rows)

    def test_deterministic_player_points_answer_uses_api_row_only(self) -> None:
        answer = deterministic_api_answer(
            "Cuantos puntos por partido tiene Austin Reaves?",
            [
                NbaApiResult(
                    kind="player_stats",
                    title="Estadísticas de Austin Reaves",
                    summary="Fila de temporada regular.",
                    fields=["SEASON_ID", "PTS"],
                    rows=[{"SEASON_ID": "2025-26", "PTS": 18.4}],
                )
            ],
        )

        self.assertEqual(
            answer,
            "Austin Reaves tiene 18.4 puntos por partido en 2025-26. [NBA API 1]",
        )

    def test_deterministic_player_stats_answer_uses_requested_season_row(self) -> None:
        answer = deterministic_api_answer(
            "Stats de Curry en 2024",
            [
                NbaApiResult(
                    kind="player_stats",
                    title="Estadísticas de Stephen Curry",
                    summary="Fila de temporada regular 2023-24.",
                    fields=["SEASON_ID", "PTS", "REB", "AST"],
                    rows=[{"SEASON_ID": "2023-24", "PTS": 26.4, "REB": 4.5, "AST": 5.1}],
                )
            ],
        )

        self.assertEqual(
            answer,
            "Stephen Curry promedia 26.4 puntos, 4.5 rebotes y 5.1 asistencias en 2023-24. [NBA API 1]",
        )

    def test_deterministic_player_percentage_answer_is_human_readable(self) -> None:
        answer = deterministic_api_answer(
            "What is Curry's 3pt percentage?",
            [
                NbaApiResult(
                    kind="player_stats",
                    title="Estadísticas de Stephen Curry",
                    summary="Regular season.",
                    fields=["SEASON_ID", "FG3_PCT"],
                    rows=[{"SEASON_ID": "2025-26", "FG3_PCT": 0.421}],
                )
            ],
        )
        self.assertEqual(answer, "Stephen Curry tiene 42.1% de acierto en triples en 2025-26. [NBA API 1]")

    def test_deterministic_standings_answer_handles_wins_question(self) -> None:
        answer = deterministic_api_answer(
            "Cuantos partidos han ganado los Lakers?",
            [
                NbaApiResult(
                    kind="standings",
                    title="Clasificación NBA 2025-26: Los Angeles Lakers",
                    summary="Balance.",
                    fields=["TeamCity", "TeamName", "WINS", "LOSSES"],
                    rows=[
                        {
                            "TeamCity": "Los Angeles",
                            "TeamName": "Lakers",
                            "WINS": 51,
                            "LOSSES": 31,
                        }
                    ],
                )
            ],
        )

        self.assertEqual(
            answer,
            "Los Angeles Lakers han ganado 51 partidos y han perdido 31 en la temporada regular consultada. [NBA API 1]",
        )

    def test_deterministic_ranked_standings_answer_handles_conference_finish(self) -> None:
        answer = deterministic_api_answer(
            "Que equipo quedó segundo en la temporada 24 en este?",
            [
                NbaApiResult(
                    kind="standings",
                    title="Clasificación NBA 2023-24: Conferencia East",
                    summary="Balance.",
                    fields=["TeamCity", "TeamName", "Conference", "PlayoffRank", "WINS", "LOSSES"],
                    rows=[
                        {
                            "TeamCity": "New York",
                            "TeamName": "Knicks",
                            "Conference": "East",
                            "PlayoffRank": 2,
                            "WINS": 50,
                            "LOSSES": 32,
                        }
                    ],
                )
            ],
        )

        self.assertEqual(
            answer,
            "New York Knicks va 50-32, puesto 2 de la conferencia East. [NBA API 1]",
        )

    def test_deterministic_league_leader_answer(self) -> None:
        answer = deterministic_api_answer(
            "Quien es el jugador con más rebotes por partido?",
            [
                NbaApiResult(
                    kind="league_leaders",
                    title="Líderes NBA 2025-26 - rebotes por partido",
                    summary="Ranking.",
                    fields=["RANK", "PLAYER", "TEAM", "REB"],
                    rows=[{"RANK": 1, "PLAYER": "Nikola Jokić", "TEAM": "DEN", "REB": 12.9}],
                )
            ],
        )

        self.assertEqual(
            answer,
            "El líder NBA en rebotes por partido es Nikola Jokić (DEN) con 12.9. [NBA API 1]",
        )

    def test_deterministic_league_average_answer(self) -> None:
        answer = deterministic_api_answer(
            "Cual es el promedio de acierto en triples?",
            [
                NbaApiResult(
                    kind="league_average",
                    title="Promedio NBA 2025-26 - porcentaje de triples",
                    summary="Agregado.",
                    fields=["SEASON", "STAT", "VALUE", "TEAMS", "METHOD"],
                    rows=[
                        {
                            "SEASON": "2025-26",
                            "STAT": "porcentaje de triples",
                            "VALUE": 0.36,
                            "TEAMS": 30,
                            "METHOD": "FG3M/FG3A agregado de todos los equipos",
                        }
                    ],
                )
            ],
        )

        self.assertEqual(
            answer,
            "El promedio NBA de porcentaje de triples es 0.36 en 2025-26 (FG3M/FG3A agregado de todos los equipos, 30 equipos). [NBA API 1]",
        )

    def test_deterministic_champion_answer(self) -> None:
        answer = deterministic_api_answer(
            "Ok y q equipo ganó la liga en el 2019?",
            [
                NbaApiResult(
                    kind="champion",
                    title="Campeón NBA 2018-19",
                    summary="Finals.",
                    fields=["SEASON", "CHAMPION", "RUNNER_UP", "SERIES"],
                    rows=[
                        {
                            "SEASON": "2018-19",
                            "CHAMPION": "Toronto Raptors",
                            "RUNNER_UP": "Golden State Warriors",
                            "SERIES": "4-2",
                        }
                    ],
                )
            ],
        )

        self.assertEqual(
            answer,
            "El campeón NBA de la temporada 2018-19 fue Toronto Raptors; ganó la final 4-2 contra Golden State Warriors. [NBA API 1]",
        )

    def test_deterministic_playoff_round_answer_uses_schedule_rows(self) -> None:
        answer = deterministic_api_answer(
            "Se han clasificado los Lakers para finales de conferencia?",
            [
                NbaApiResult(
                    kind="playoff_team_path",
                    title="Playoffs de Los Angeles Lakers 2025-26",
                    summary="Partidos de playoffs.",
                    fields=["fecha", "ronda", "visitante", "PTS visitante", "local", "PTS local"],
                    rows=[
                        {
                            "fecha": "2026-05-05",
                            "ronda": "Conference Semifinals",
                            "visitante": "Los Angeles Lakers",
                            "PTS visitante": 90,
                            "local": "Oklahoma City Thunder",
                            "PTS local": 108,
                        },
                        {
                            "fecha": "2026-05-07",
                            "ronda": "Conference Semifinals",
                            "visitante": "Los Angeles Lakers",
                            "PTS visitante": 107,
                            "local": "Oklahoma City Thunder",
                            "PTS local": 125,
                        },
                    ],
                )
            ],
        )

        self.assertIsNotNone(answer)
        assert answer is not None
        self.assertIn("No:", answer)
        self.assertIn("Conference Semifinals", answer)
        self.assertIn("Oklahoma City Thunder", answer)

    def test_deterministic_mvp_candidates_answer_is_explicit_about_proxy(self) -> None:
        answer = deterministic_api_answer(
            "Quien es el MVP actual?",
            [
                NbaApiResult(
                    kind="mvp_candidates",
                    title="Candidatos MVP NBA 2025-26",
                    summary="Proxy.",
                    fields=["RANK", "PLAYER", "TEAM", "PTS", "REB", "AST", "EFF"],
                    rows=[
                        {
                            "RANK": 1,
                            "PLAYER": "Nikola Jokić",
                            "TEAM": "DEN",
                            "PTS": 29.1,
                            "REB": 12.9,
                            "AST": 10.7,
                            "EFF": 41.0,
                        }
                    ],
                )
            ],
        )

        self.assertIsNotNone(answer)
        assert answer is not None
        self.assertIn("no confirma", answer.lower())
        self.assertIn("Nikola", answer)

    def test_plan_league_leaders_top_5_scorers(self) -> None:
        plan = build_nba_query_plan("Quiénes son los 5 máximos anotadores de la liga esta temporada y qué promedios tienen?")
        self.assertIsNotNone(plan)
        assert plan is not None
        self.assertEqual(plan.intent, "league_leaders")
        self.assertEqual(plan.stat, "PTS")
        self.assertEqual(plan.limit, 5)

    def test_find_player_does_not_extract_interrogatives_or_proper_nouns(self) -> None:
        self.assertIsNone(find_player("Quiénes son los 5 mejores de la liga"))
        self.assertIsNone(find_player("Tabla de posiciones del Este"))

    def test_deterministic_league_leaders_top_5_answer(self) -> None:
        results = [
            NbaApiResult(
                kind="league_leaders",
                title="Líderes NBA 2025-26 - puntos por partido",
                summary="Ranking.",
                fields=["RANK", "PLAYER", "TEAM", "PTS"],
                rows=[
                    {"RANK": 1, "PLAYER": "Luka Dončić", "TEAM": "DAL", "PTS": 33.5},
                    {"RANK": 2, "PLAYER": "Shai Gilgeous-Alexander", "TEAM": "OKC", "PTS": 31.1},
                    {"RANK": 3, "PLAYER": "Anthony Edwards", "TEAM": "MIN", "PTS": 28.8},
                ],
            )
        ]
        answer = deterministic_api_answer("Quiénes son los 3 máximos anotadores?", results)
        self.assertIsNotNone(answer)
        assert answer is not None
        self.assertIn("Luka Dončić", answer)
        self.assertIn("33.5", answer)
        self.assertIn("Shai Gilgeous-Alexander", answer)
        self.assertIn("[NBA API 1]", answer)


if __name__ == "__main__":
    unittest.main()
