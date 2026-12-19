"""Resolucion de entidades NBA: jugadores, equipos y alias de usuario."""

from __future__ import annotations

import re
from functools import lru_cache
from typing import Any

from .nba_semantics import normalize_query

FALLBACK_ACTIVE_PLAYERS = (
    {"id": 1630559, "full_name": "Austin Reaves"},
    {"id": 1629029, "full_name": "Luka Doncic"},
    {"id": 2544, "full_name": "LeBron James"},
)
PLAYER_NAME_STOPWORDS = {
    "actual",
    "acierto",
    "ahora",
    "anotador",
    "anotadores",
    "asistencias",
    "asistidor",
    "asistidores",
    "bloqueador",
    "bloqueadores",
    "bloqueos",
    "buenas",
    "buenos",
    "busca",
    "campeon",
    "campeón",
    "campeonato",
    "como",
    "cómo",
    "con",
    "conferencia",
    "cual",
    "cuál",
    "cuales",
    "cuáles",
    "cuando",
    "cuándo",
    "cuanta",
    "cuánta",
    "cuantas",
    "cuántas",
    "cuanto",
    "cuánto",
    "cuantos",
    "cuántos",
    "cuenta",
    "cuentame",
    "cuéntame",
    "dame",
    "dar",
    "de",
    "del",
    "dime",
    "division",
    "división",
    "donde",
    "dónde",
    "el",
    "en",
    "equipo",
    "equipos",
    "estadisticas",
    "estadísticas",
    "este",
    "estan",
    "están",
    "esta",
    "finales",
    "for",
    "funcionando",
    "hola",
    "jugador",
    "jugadores",
    "la",
    "leaders",
    "lider",
    "líder",
    "lideres",
    "líderes",
    "liga",
    "lista",
    "listame",
    "lístate",
    "los",
    "mas",
    "más",
    "maxima",
    "máxima",
    "maximas",
    "máximas",
    "maximo",
    "máximo",
    "maximos",
    "máximos",
    "mayor",
    "mayores",
    "mejor",
    "mejores",
    "minimo",
    "mínimo",
    "muestra",
    "muestrame",
    "muéstrame",
    "nba",
    "oeste",
    "para",
    "partido",
    "partidos",
    "pasador",
    "pasadores",
    "per",
    "plantilla",
    "playoff",
    "playoffs",
    "por",
    "por que",
    "por qué",
    "porque",
    "porcentaje",
    "primer",
    "primera",
    "primeras",
    "primero",
    "primeros",
    "promedia",
    "promedio",
    "promedios",
    "puntos",
    "que",
    "qué",
    "quien",
    "quién",
    "quienes",
    "quiénes",
    "reboteador",
    "reboteadores",
    "rebotes",
    "robos",
    "roster",
    "saludos",
    "segunda",
    "segundas",
    "segundo",
    "segundos",
    "stats",
    "tabla",
    "taponador",
    "taponadores",
    "tapones",
    "temporada",
    "tercero",
    "terceros",
    "tiene",
    "tiro",
    "tiros",
    "top",
    "triple",
    "triples",
    "triplista",
    "triplistas",
    "ultimo",
    "último",
    "ultimos",
    "últimos",
}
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


@lru_cache(maxsize=1)
def active_players() -> tuple[dict[str, Any], ...]:
    try:
        from nba_api.stats.static import players
    except ImportError:
        return tuple(dict(player) for player in FALLBACK_ACTIVE_PLAYERS)

    return tuple(dict(player) for player in players.get_active_players())


@lru_cache(maxsize=1)
def all_players() -> tuple[dict[str, Any], ...]:
    try:
        from nba_api.stats.static import players
    except ImportError:
        return tuple(dict(player) for player in FALLBACK_ACTIVE_PLAYERS)

    return tuple(dict(player) for player in players.get_players())


@lru_cache(maxsize=1)
def nba_teams() -> tuple[dict[str, Any], ...]:
    try:
        from nba_api.stats.static import teams
    except ImportError:
        return tuple(dict(team) for team in FALLBACK_TEAMS)

    return tuple(dict(team) for team in teams.get_teams())


def find_player(question: str) -> dict[str, Any] | None:
    lowered = normalize_query(question)
    known_player = find_known_player(lowered)
    if known_player:
        return known_player

    candidate_name, is_explicit = extract_player_name_candidate(question)
    if not candidate_name:
        return None

    known_candidate = lookup_player_by_name(candidate_name)
    if known_candidate:
        return known_candidate
    words = candidate_name.split()
    if (is_explicit or len(words) >= 2) and not find_team(candidate_name):
        return {"id": None, "full_name": title_case_name(candidate_name)}
    return None


def find_known_player(lowered_question: str) -> dict[str, Any] | None:
    for player in active_players():
        full_name = player.get("full_name", "")
        if full_name and normalize_query(full_name) in lowered_question:
            return player

    words = set(player_words(lowered_question))
    if not words:
        return None
    candidates = player_matches(words, active_players())
    return best_player_match(candidates)


def lookup_player_by_name(name: str) -> dict[str, Any] | None:
    words = set(player_words(name))
    if not words:
        return None
    candidates = player_matches(words, active_players())
    if not candidates:
        candidates = player_matches(words, all_players())
    return best_player_match(candidates)


def player_matches(
    query_words: set[str],
    players: tuple[dict[str, Any], ...],
) -> list[tuple[int, dict[str, Any]]]:
    candidates = []
    for player in players:
        full_name = str(player.get("full_name", ""))
        name_words = player_words(full_name)
        if not name_words:
            continue
        overlap = query_words & set(name_words)
        if not overlap:
            continue
        if query_words.issubset(set(name_words)):
            score = 100 + len(query_words)
        elif len(query_words) == 1 and next(iter(query_words)) in {name_words[0], name_words[-1]}:
            score = 70
        else:
            score = 20 + len(overlap)
        candidates.append((score, player))
    return candidates


def best_player_match(candidates: list[tuple[int, dict[str, Any]]]) -> dict[str, Any] | None:
    if not candidates:
        return None
    candidates.sort(
        key=lambda item: (
            item[0],
            bool(item[1].get("is_active", True)),
            int(item[1].get("id") or 0),
        ),
        reverse=True,
    )
    best_score, best_player = candidates[0]
    if best_score < 70:
        return None
    if len(candidates) > 1 and candidates[1][0] == best_score:
        return None
    return best_player


def extract_player_name_candidate(question: str) -> tuple[str | None, bool]:
    lowered = normalize_query(question)
    patterns = (
        r"(?:stats|estadisticas|promedio|promedios|puntos|rebotes|asistencias|robos|tapones|bloqueos)\s+(?:de|del|for)\s+(.+)",
        r"(?:tiene|promedia)\s+(.+)",
    )
    for pattern in patterns:
        match = re.search(pattern, lowered)
        if match:
            candidate = clean_player_name_candidate(match.group(1))
            if candidate:
                return candidate, True

    proper_names = re.findall(
        r"\b[A-ZÁÉÍÓÚÑ][a-zA-ZÀ-ÿ'.-]+(?:\s+[A-ZÁÉÍÓÚÑ][a-zA-ZÀ-ÿ'.-]+){0,3}",
        question,
    )
    for proper_name in proper_names:
        candidate = clean_player_name_candidate(proper_name)
        if candidate:
            return candidate, False
    return None, False


def clean_player_name_candidate(text: str) -> str | None:
    cleaned = re.sub(r"[?¿!¡,.;:]+", " ", text)
    cleaned = re.sub(
        r"\b(?:en|del|de|temporada|season)\s+(?:el\s+)?(?:20)?\d{2}\b",
        " ",
        normalize_query(cleaned),
    )
    cleaned = re.sub(r"\b20\d{2}\b", " ", cleaned)
    for suffix in (
        " esta temporada",
        " temporada actual",
        " en la nba",
        " actual",
        " ahora",
    ):
        if suffix in normalize_query(cleaned):
            cleaned = re.split(re.escape(suffix), normalize_query(cleaned), maxsplit=1)[0]
            break
    words = [
        word
        for word in player_words(cleaned)
        if word not in PLAYER_NAME_STOPWORDS and len(word) > 1
    ]
    if not words or all(len(word) <= 2 for word in words):
        return None
    return " ".join(words)


def player_words(text: str) -> list[str]:
    return re.findall(r"[a-z0-9]+", normalize_query(text))


def title_case_name(name: str) -> str:
    return " ".join(part.capitalize() for part in player_words(name))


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
        for alias in aliases:
            if not alias:
                continue
            if alias == "la":
                # Only match "la" if it is capitalized as "LA" in raw_question
                if not re.search(r"\bLA\b", raw_question):
                    continue
            if re.search(rf"\b{re.escape(alias)}\b", lowered):
                return team

        abbreviation = str(team.get("abbreviation", "")).upper()
        if abbreviation and abbreviation not in unsafe_abbreviations:
            if re.search(rf"\b{re.escape(abbreviation)}\b", raw_question, flags=re.IGNORECASE):
                return team
    return None
