from __future__ import annotations

import sys
import unittest
from datetime import date
from pathlib import Path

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
    find_team,
    maybe_fetch_nba_api,
    nba_api_results_to_prompt,
    nba_api_results_to_dict,
)


class NbaToolsTests(unittest.TestCase):
    def test_current_nba_season_uses_october_boundary(self) -> None:
        self.assertEqual(current_nba_season(date(2026, 5, 3)), "2025-26")
        self.assertEqual(current_nba_season(date(2026, 10, 1)), "2026-27")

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
            detect_nba_api_intent("Como han quedado los Lakers en sus ultimos partidos?"),
            "team_games",
        )
        self.assertIsNone(
            detect_nba_api_intent("Que es una violacion de pasos segun las reglas?")
        )
        self.assertIsNone(
            detect_nba_api_intent(
                "Que medidas tiene la NBA para evitar que los equipos consigan demasiado poder baloncestistico?"
            )
        )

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

    def test_team_detection_does_not_treat_spanish_por_as_portland(self) -> None:
        self.assertIsNone(find_team("Cuantos puntos por partido tiene Austin Reaves?"))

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


if __name__ == "__main__":
    unittest.main()
