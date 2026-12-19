"""Vocabulario, aliases y glosario usados por la recuperacion."""

from __future__ import annotations

RULES_HINT_TERMS = {
    "duracion",
    "duración",
    "dura un partido",
    "dura el partido",
    "game duration",
    "game length",
    "traveling",
    "travelling",
    "reglamento",
    "regla",
    "reglas",
    "steps",
    "pasos",
    "violation",
    "violacion",
    "violación",
    "violaciones",
    "falta",
    "faltas",
    "falta personal",
    "falta flagrante",
    "faltas flagrantes",
    "flagrante",
    "flagrantes",
    "foul",
    "faul",
    "double dribble",
    "dribble",
    "goaltending",
    "jump ball",
    "free throw",
    "tiro libre",
    "tiros libres",
    "three seconds",
    "shot clock",
    "reloj de posesion",
    "reloj de posesión",
    "coach's challenge",
    "coach challenge",
    "challenge",
    "instant replay",
    "replay review",
    "basket interference",
    "backcourt",
    "campo atras",
    "campo atrás",
    "throw-in",
    "out of bounds",
    "fuera de banda",
    "balon fuera",
    "balón fuera",
    "timeout",
    "tiempo muerto",
    "technical foul",
    "falta tecnica",
    "falta técnica",
    "flagrant foul",
    "clear path",
    "defensive three seconds",
    "restricted area",
    "zona restringida",
    "nba playing rules",
    "playing rules",
    "referee",
    "official rule",
    "periodo",
    "período",
    "period",
    "playing time",
    "tiempo de juego",
}

CBA_HINT_TERMS = {
    "cap salarial",
    "salary cap",
    "excede el limite salarial",
    "excede el límite salarial",
    "supera el limite salarial",
    "supera el límite salarial",
    "limite salarial",
    "límite salarial",
    "luxury tax",
    "tax level",
    "first apron",
    "second apron",
    "apron",
    "bird rights",
    "mid-level exception",
    "bi-annual exception",
    "traded player exception",
    "trade exception",
    "trade",
    "waiver",
    "collective bargaining agreement",
    "competitive balance",
    "equilibrio competitivo",
    "igualdad competitiva",
    "paridad",
    "poder baloncestistico",
    "poder baloncestístico",
    "poder baloncestico",
    "poder baloncéstico",
    "demasiado poder",
    "bargain",
    "bargaining",
    "negociacion colectiva",
    "negociación colectiva",
    "cba",
    "cba actual",
    "cba vigente",
    "actual cba",
    "current cba",
    "new cba",
    "vigente",
    "contract",
    "rookie scale",
    "free agency",
    "moratorium",
    "cap hold",
    "free agent amount",
    "sign-and-trade",
    "sign and trade",
    "qualifying offer",
    "restricted free agent",
    "unrestricted free agent",
    "rookie scale contract",
    "two-way contract",
    "team salary",
    "minimum team salary",
    "basketball related income",
    "bri",
    "base year compensation",
    "designated veteran",
    "designated rookie",
    "extension",
    "matching rights",
    "right of first refusal",
    "hard cap",
    "play-in",
    "in-season tournament",
    "nba cup",
}

CBA_DEFINITION_ALIASES = {
    "cap salarial": ["salary cap"],
    "limite salarial": ["salary cap"],
    "límite salarial": ["salary cap"],
    "luxury tax": ["tax level"],
    "tax": ["tax level"],
    "tax level": ["luxury tax", "team salary exceeds the tax level"],
    "impuesto de lujo": ["tax level", "luxury tax", "team salary exceeds the tax level"],
    "apron": ["tax apron", "first apron", "second apron"],
    "first apron": ["tax apron", "first apron", "apron"],
    "second apron": ["tax apron", "second apron", "apron"],
    "primer apron": ["first apron", "tax apron", "apron"],
    "segundo apron": ["second apron", "tax apron", "apron"],
    "bird rights": ["qualifying veteran free agent exception", "larry bird exception"],
    "mid-level exception": [
        "mid-level salary exception",
        "taxpayer mid-level salary exception",
        "non-taxpayer mid-level salary exception",
    ],
    "taxpayer mid-level": [
        "taxpayer mid-level salary exception",
        "mid-level salary exception",
    ],
    "taxpayer mid-level exception": [
        "taxpayer mid-level salary exception",
        "mid-level salary exception",
    ],
    "mle": [
        "mid-level salary exception",
        "taxpayer mid-level salary exception",
        "non-taxpayer mid-level salary exception",
    ],
    "bi-annual exception": ["bi-annual exception", "exception"],
    "trade exception": ["traded player exception", "trade exception"],
    "traded player exception": ["traded player exception", "simultaneous trade", "non-simultaneous trade"],
    "sign and trade": ["sign-and-trade", "simultaneous trade and signing"],
    "sign-and-trade": ["simultaneous trade and signing"],
    "cap hold": ["free agent amount", "cap hold"],
    "free agent amount": ["cap hold", "free agent amount"],
    "team salary": ["Team Salary", "Salary Cap", "Tax Level"],
    "minimum team salary": ["Minimum Team Salary", "Salary Cap"],
    "hard cap": ["tax apron", "apron", "hard cap"],
    "bri": ["Basketball Related Income", "BRI"],
    "basketball related income": ["Basketball Related Income", "BRI"],
    "right of first refusal": ["right of first refusal", "matching rights", "restricted free agent"],
    "matching rights": ["right of first refusal", "restricted free agent"],
    "rookie scale contract": ["rookie scale contract"],
    "cba": ["collective bargaining agreement", "Agreement", "entered into as of June 28, 2023"],
    "cba actual": ["current Agreement", "Agreement", "entered into as of June 28, 2023"],
    "cba vigente": ["current Agreement", "Agreement", "entered into as of June 28, 2023"],
    "actual cba": ["current Agreement", "Agreement", "entered into as of June 28, 2023"],
    "current cba": ["current Agreement", "Agreement", "entered into as of June 28, 2023"],
    "new cba": ["current Agreement", "Agreement", "entered into as of June 28, 2023"],
    "bargain": ["collective bargaining", "collective bargaining agreement", "bargaining process"],
    "bargaining": ["collective bargaining", "collective bargaining agreement", "bargaining process"],
    "negociacion colectiva": ["collective bargaining", "collective bargaining agreement"],
    "negociación colectiva": ["collective bargaining", "collective bargaining agreement"],
}

RULES_DEFINITION_ALIASES = {
    "steps": ["steps", "pivot foot", "traveling violation", "traveling"],
    "pasos": ["steps", "pivot foot", "traveling violation", "traveling"],
    "traveling": ["traveling violation", "steps", "pivot foot"],
    "travelling": ["travelling violation", "traveling violation"],
    "double dribble": ["dribble"],
    "coach's challenge": ["coach's challenge", "coach’s challenge"],
    "coach’s challenge": ["coach's challenge", "coach’s challenge"],
    "reloj de posesion": ["shot clock", "24-second violation"],
    "reloj de posesión": ["shot clock", "24-second violation"],
    "campo atras": ["backcourt violation", "frontcourt"],
    "campo atrás": ["backcourt violation", "frontcourt"],
    "interferencia": ["goaltending", "basket interference"],
    "tres segundos defensivos": ["defensive three seconds"],
    "falta tecnica": ["technical foul"],
    "falta técnica": ["technical foul"],
    "falta flagrante": ["flagrant foul"],
    "falta de camino claro": ["clear path foul"],
    "saque": ["throw-in", "out-of-bounds"],
    "fuera de banda": ["out-of-bounds", "throw-in"],
    "tiro libre": ["free throw"],
    "salto entre dos": ["jump ball"],
    "tiempo muerto": ["timeout"],
    "zona restringida": ["restricted area"],
}

RETRIEVAL_TERM_ALIASES = {
    "cuanto dura": [
        "timing",
        "all periods of regulation play in the nba will be twelve minutes",
        "all overtime periods of play will be five minutes",
    ],
    "cuánto dura": [
        "timing",
        "all periods of regulation play in the nba will be twelve minutes",
        "all overtime periods of play will be five minutes",
    ],
    "duracion": [
        "timing",
        "all periods of regulation play in the nba will be twelve minutes",
        "all overtime periods of play will be five minutes",
    ],
    "duración": [
        "timing",
        "all periods of regulation play in the nba will be twelve minutes",
        "all overtime periods of play will be five minutes",
    ],
    "pasos": ["steps", "pivot foot", "traveling", "traveling violation"],
    "steps": ["steps", "pivot foot", "traveling", "traveling violation"],
    "falta": ["foul", "personal foul"],
    "faltas": ["foul", "personal foul"],
    "doble drible": ["double dribble"],
    "dobles": ["double dribble"],
    "cap salarial": ["salary cap", "maximum allowable team salary"],
    "limite salarial": ["salary cap", "maximum allowable team salary"],
    "límite salarial": ["salary cap", "maximum allowable team salary"],
    "salary cap": [
        "maximum allowable team salary",
        "article vii section 2",
        "Team Salary may not exceed the Salary Cap",
        "exceptions to the rule that a Team's Team Salary may not exceed the Salary Cap",
        "salary cap minimum team salary tax level apron",
    ],
    "excede el limite salarial": [
        "Team Salary may not exceed the Salary Cap",
        "exceptions to the rule that a Team's Team Salary may not exceed the Salary Cap",
        "Salary Cap plus any additional amounts authorized pursuant to the Exceptions",
        "Article VII Section 6",
    ],
    "excede el límite salarial": [
        "Team Salary may not exceed the Salary Cap",
        "exceptions to the rule that a Team's Team Salary may not exceed the Salary Cap",
        "Salary Cap plus any additional amounts authorized pursuant to the Exceptions",
        "Article VII Section 6",
    ],
    "supera el limite salarial": [
        "Team Salary may not exceed the Salary Cap",
        "exceptions to the rule that a Team's Team Salary may not exceed the Salary Cap",
        "Salary Cap plus any additional amounts authorized pursuant to the Exceptions",
        "Article VII Section 6",
    ],
    "supera el límite salarial": [
        "Team Salary may not exceed the Salary Cap",
        "exceptions to the rule that a Team's Team Salary may not exceed the Salary Cap",
        "Salary Cap plus any additional amounts authorized pursuant to the Exceptions",
        "Article VII Section 6",
    ],
    "luxury tax": [
        "tax level",
        "required to pay a tax",
        "team salary exceeds the tax level",
        "taxpayer",
    ],
    "tax level": [
        "luxury tax",
        "required to pay a tax",
        "team salary exceeds the tax level",
    ],
    "impuesto de lujo": [
        "luxury tax",
        "tax level",
        "required to pay a tax",
        "team salary exceeds the tax level",
    ],
    "mid-level exception": [
        "mid-level salary exception",
        "taxpayer mid-level salary exception",
        "non-taxpayer mid-level salary exception",
        "Article VII Section 6",
    ],
    "mid-level": [
        "mid-level salary exception",
        "taxpayer mid-level salary exception",
        "non-taxpayer mid-level salary exception",
        "Article VII Section 6",
    ],
    "mle": [
        "mid-level salary exception",
        "taxpayer mid-level salary exception",
        "non-taxpayer mid-level salary exception",
        "Article VII Section 6",
    ],
    "taxpayer mid-level": [
        "taxpayer mid-level salary exception",
        "mid-level salary exception",
        "Article VII Section 6",
    ],
    "first apron": [
        "tax apron",
        "first apron",
        "second apron",
        "team salary",
        "restrictions",
        "exceptions",
    ],
    "second apron": [
        "tax apron",
        "second apron",
        "first apron",
        "team salary",
        "restrictions",
        "exceptions",
    ],
    "apron": [
        "tax apron",
        "first apron",
        "second apron",
        "team salary",
        "tax level",
    ],
    "primer apron": [
        "first apron",
        "tax apron",
        "team salary",
        "restrictions",
    ],
    "segundo apron": [
        "second apron",
        "tax apron",
        "team salary",
        "restrictions",
    ],
    "hard cap": [
        "tax apron",
        "first apron",
        "apron",
        "team salary may not exceed",
        "hard cap",
    ],
    "cap hold": [
        "free agent amount",
        "cap hold",
        "team salary",
        "free agent",
    ],
    "trade exception": [
        "traded player exception",
        "non-simultaneous trade",
        "simultaneous trade",
        "trade exception",
    ],
    "traded player exception": [
        "traded player exception",
        "non-simultaneous trade",
        "simultaneous trade",
    ],
    "bi-annual exception": [
        "bi-annual exception",
        "exception",
        "team salary",
    ],
    "bird rights": [
        "qualifying veteran free agent exception",
        "larry bird exception",
        "free agent",
        "team salary",
    ],
    "derechos bird": [
        "qualifying veteran free agent exception",
        "larry bird exception",
        "free agent",
        "team salary",
    ],
    "right of first refusal": [
        "right of first refusal",
        "restricted free agent",
        "matching",
        "first refusal exercise notice",
    ],
    "derecho de tanteo": [
        "right of first refusal",
        "restricted free agent",
        "matching",
        "first refusal exercise notice",
    ],
    "poder baloncestistico": [
        "preserve the essential benefits",
        "Salary Cap",
        "Exceptions to the Salary Cap",
        "Rookie Scale",
        "Right of First Refusal",
        "Maximum Player Salary",
        "free agency",
        "Tax Arrangement",
    ],
    "poder baloncestístico": [
        "preserve the essential benefits",
        "Salary Cap",
        "Exceptions to the Salary Cap",
        "Rookie Scale",
        "Right of First Refusal",
        "Maximum Player Salary",
        "free agency",
        "Tax Arrangement",
    ],
    "equilibrio competitivo": [
        "preserve the essential benefits",
        "Salary Cap",
        "Exceptions to the Salary Cap",
        "Rookie Scale",
        "Right of First Refusal",
        "Maximum Player Salary",
        "free agency",
        "Tax Arrangement",
    ],
    "demasiado poder": [
        "preserve the essential benefits",
        "Salary Cap",
        "Exceptions to the Salary Cap",
        "Rookie Scale",
        "Right of First Refusal",
        "Maximum Player Salary",
        "free agency",
        "Tax Arrangement",
    ],
    "cba vigente": [
        "current Agreement",
        "Agreement",
        "entered into as of June 28, 2023",
        "July 1, 2023",
        "2029-30 Salary Cap Year",
        "Article XXXIX",
    ],
    "cba actual": [
        "current Agreement",
        "Agreement",
        "entered into as of June 28, 2023",
        "July 1, 2023",
        "2029-30 Salary Cap Year",
        "Article XXXIX",
    ],
    "actual cba": [
        "current Agreement",
        "Agreement",
        "entered into as of June 28, 2023",
        "July 1, 2023",
        "2029-30 Salary Cap Year",
        "Article XXXIX",
    ],
    "vigente": [
        "current Agreement",
        "Agreement",
        "entered into as of June 28, 2023",
        "July 1, 2023",
        "2029-30 Salary Cap Year",
        "Article XXXIX",
    ],
    "no vigente": [
        "2017 CBA",
        "effective July 1, 2017 through June 30, 2023",
        "current Agreement",
        "Agreement",
    ],
    "current cba": [
        "current Agreement",
        "Agreement",
        "entered into as of June 28, 2023",
        "July 1, 2023",
        "2029-30 Salary Cap Year",
        "Article XXXIX",
    ],
    "nuevo cba": [
        "new Collective Bargaining Agreement",
        "current Agreement",
        "Agreement",
        "entered into as of June 28, 2023",
        "July 1, 2023",
    ],
    "2017 cba": [
        "2017 CBA",
        "effective July 1, 2017 through June 30, 2023",
        "previous CBA",
    ],
    "2023 cba": [
        "Agreement",
        "entered into as of June 28, 2023",
        "July 1, 2023",
        "2029-30 Salary Cap Year",
    ],
    "bargain": [
        "collective bargaining agreement",
        "collective bargaining",
        "bargaining process",
        "NBA and the Players Association",
    ],
    "bargaining": [
        "collective bargaining agreement",
        "collective bargaining",
        "bargaining process",
        "NBA and the Players Association",
    ],
    "negociacion colectiva": [
        "collective bargaining agreement",
        "collective bargaining",
        "bargaining process",
        "NBA and the Players Association",
    ],
    "negociación colectiva": [
        "collective bargaining agreement",
        "collective bargaining",
        "bargaining process",
        "NBA and the Players Association",
    ],
    "reloj de posesion": ["shot clock", "24-second violation"],
    "reloj de posesión": ["shot clock", "24-second violation"],
    "24 segundos": ["shot clock", "24-second violation"],
    "ocho segundos": ["eight seconds", "backcourt", "frontcourt"],
    "8 segundos": ["eight seconds", "backcourt", "frontcourt"],
    "campo atras": ["backcourt violation", "frontcourt", "backcourt"],
    "campo atrás": ["backcourt violation", "frontcourt", "backcourt"],
    "interferencia": ["goaltending", "basket interference"],
    "goaltending": ["goaltending", "basket interference"],
    "tres segundos defensivos": ["defensive three seconds"],
    "tres segundos": ["three seconds", "defensive three seconds"],
    "falta tecnica": ["technical foul"],
    "falta técnica": ["technical foul"],
    "falta flagrante": ["flagrant foul"],
    "flagrant": ["flagrant foul"],
    "falta de camino claro": ["clear path foul"],
    "clear path": ["clear path foul"],
    "bloqueo": ["blocking foul", "block-charge"],
    "carga": ["charging foul", "block-charge"],
    "pantalla ilegal": ["illegal screen", "offensive foul"],
    "saque": ["throw-in", "out-of-bounds"],
    "fuera de banda": ["out-of-bounds", "throw-in"],
    "tiro libre": ["free throw", "free throw lane"],
    "salto entre dos": ["jump ball", "held ball"],
    "balon retenido": ["held ball", "jump ball"],
    "balón retenido": ["held ball", "jump ball"],
    "tiempo muerto": ["timeout", "mandatory timeout"],
    "zona restringida": ["restricted area", "block-charge"],
    "area restringida": ["restricted area", "block-charge"],
    "área restringida": ["restricted area", "block-charge"],
    "derechos bird": ["bird rights", "qualifying veteran free agent exception"],
    "coach's challenge": [
        "rule 14",
        "coach's challenge",
        "challenge",
        "instant replay review",
        "personal foul",
        "out-of-bounds violation",
        "goaltending",
        "basket interference",
        "timeout",
    ],
    "coach challenge": [
        "rule 14",
        "coach's challenge",
        "challenge",
        "instant replay review",
        "personal foul",
        "out-of-bounds violation",
        "goaltending",
        "basket interference",
        "timeout",
    ],
    "challenge del entrenador": [
        "rule 14",
        "coach's challenge",
        "challenge",
        "instant replay review",
        "personal foul",
        "out-of-bounds violation",
        "goaltending",
        "basket interference",
        "timeout",
    ],
    "qualifying offer": [
        "qualifying offer",
        "article xi section 1(e)",
        "restricted free agent",
        "right of first refusal",
        "first refusal exercise notice",
    ],
    "oferta cualificada": [
        "qualifying offer",
        "article xi section 1(e)",
        "restricted free agent",
        "right of first refusal",
        "first refusal exercise notice",
    ],
    "play-in": [
        "play-in",
        "play-in game",
        "play-in tournament",
        "regular season",
        "playoffs",
    ],
    "triple": ["three point field goal", "three-point", "three point"],
    "tres puntos": ["three point field goal", "three-point", "three point"],
}

DOMAIN_GLOSSARY = {
    "nba": (
        "NBA significa National Basketball Association. Es la liga profesional "
        "mas importante de baloncesto masculino en Estados Unidos y Canada. "
        "En este asistente, NBA se usa para referirse a esa liga, sus equipos, "
        "sus reglas de juego y su convenio colectivo."
    ),
    "national basketball association": (
        "National Basketball Association es el nombre completo de la NBA, la "
        "liga profesional mas importante de baloncesto masculino en Estados "
        "Unidos y Canada."
    ),
    "triple": (
        "Un triple o three-point field goal es un tiro de campo convertido desde más allá "
        "de la línea de tres puntos. Su valor básico es de 3 puntos. Sin embargo, en una misma jugada, "
        "un equipo puede conseguir un máximo de 4 puntos si el jugador recibe una falta mientras anota el triple y luego convierte el tiro libre adicional."
    ),
    "three-point field goal": (
        "A three-point field goal vale 3 puntos. Si hay falta en el lanzamiento y entra, "
        "se puede lograr una jugada de 4 puntos."
    ),
    "cba": (
        "CBA significa Collective Bargaining Agreement. Es el convenio colectivo "
        "entre la NBA y la asociacion de jugadores, y regula contratos, salarios, "
        "agencia libre, traspasos, disciplina y otras condiciones laborales."
    ),
    "collective bargaining agreement": (
        "Collective Bargaining Agreement es el nombre completo del CBA, el "
        "convenio colectivo que fija muchas reglas laborales y economicas de la NBA."
    ),
    "bargain": (
        "En este contexto, bargain/bargaining se refiere a la negociacion colectiva "
        "entre la NBA y la Players Association. El CBA es el resultado de esa negociacion."
    ),
    "bargaining": (
        "Bargaining significa negociacion colectiva: el proceso por el que la NBA y "
        "la Players Association acuerdan condiciones laborales y economicas."
    ),
    "draft": (
        "El draft de la NBA es el proceso anual por el que los equipos seleccionan "
        "jugadores elegibles, normalmente procedentes de universidad, ligas "
        "internacionales o desarrollo profesional."
    ),
    "draft lottery": (
        "La draft lottery es el sorteo que determina las primeras posiciones del "
        "draft entre equipos que no alcanzaron los playoffs, segun las reglas de la liga."
    ),
    "lottery": (
        "Lottery suele referirse a la draft lottery: el sorteo que asigna los "
        "primeros puestos del draft a ciertos equipos no clasificados para playoffs."
    ),
    "rookie": (
        "Un rookie es un jugador que disputa su primera temporada en la NBA."
    ),
    "rookie scale contract": (
        "Un rookie scale contract es el contrato inicial de muchos jugadores "
        "seleccionados en primera ronda del draft, con importes y condiciones "
        "regulados por el CBA."
    ),
    "g league": (
        "La NBA G League es la liga de desarrollo asociada a la NBA. Sirve para "
        "formar jugadores, entrenadores, arbitros y perfiles tecnicos."
    ),
    "two-way contract": (
        "Un two-way contract permite a un jugador alternar entre un equipo NBA y "
        "su afiliado de la G League, con limites y condiciones definidos por el CBA."
    ),
    "regular season": (
        "La regular season es la fase principal de la temporada NBA en la que los "
        "equipos compiten por posicionarse para playoffs y play-in."
    ),
    "playoffs": (
        "Los playoffs son la fase eliminatoria posterior a la temporada regular en "
        "la que los equipos clasificados compiten por el campeonato."
    ),
    "play-in tournament": (
        "El play-in tournament es una fase previa a los playoffs que decide algunos "
        "puestos finales de clasificacion en cada conferencia."
    ),
    "nba cup": (
        "La NBA Cup es el torneo de media temporada de la NBA. Sus partidos forman "
        "parte del calendario de temporada regular salvo la final."
    ),
    "in-season tournament": (
        "In-Season Tournament es el nombre anterior o descriptivo de la NBA Cup, "
        "el torneo de media temporada de la liga."
    ),
    "conference": (
        "Una conferencia es una de las dos grandes agrupaciones competitivas de la "
        "NBA: Eastern Conference y Western Conference."
    ),
    "division": (
        "Una division es una agrupacion de equipos dentro de cada conferencia. "
        "Ayuda a organizar calendario, clasificaciones y rivalidades historicas."
    ),
    "franchise": (
        "Una franchise es una entidad o equipo miembro de la NBA, con derechos de "
        "participacion en la liga y operaciones deportivas y comerciales propias."
    ),
    "commissioner": (
        "El commissioner es la maxima autoridad ejecutiva de la NBA y representa "
        "a la liga en decisiones disciplinarias, operativas e institucionales."
    ),
    "trade": (
        "Un trade es un traspaso entre equipos. Puede incluir jugadores, rondas de "
        "draft, dinero u otros derechos, sujeto a las reglas del CBA."
    ),
    "waiver": (
        "Un waiver es el procedimiento por el que un equipo corta a un jugador y "
        "otros equipos pueden reclamar ciertos derechos sobre su contrato antes de "
        "que quede libre, segun las reglas aplicables."
    ),
    "buyout": (
        "Un buyout es un acuerdo para terminar o modificar una relacion contractual, "
        "normalmente reduciendo parte del dinero garantizado a cambio de liberar al jugador."
    ),
    "free agency": (
        "La free agency es el periodo o situacion en la que jugadores sin contrato "
        "pueden negociar con equipos, con limites y excepciones reguladas por el CBA."
    ),
    "agencia libre": (
        "Agencia libre es la traduccion habitual de free agency: el marco en el que "
        "jugadores sin contrato pueden negociar con equipos."
    ),
    "unrestricted free agent": (
        "Un unrestricted free agent puede firmar con otro equipo sin que su equipo "
        "anterior tenga derecho automatico a igualar la oferta."
    ),
    "restricted free agent": (
        "Un restricted free agent puede recibir ofertas de otros equipos, pero su "
        "equipo anterior puede conservarlo si iguala una oferta valida."
    ),
    "moratorium": (
        "El moratorium es una ventana del calendario NBA en la que algunas operaciones "
        "pueden negociarse pero aun no formalizarse plenamente."
    ),
    "sign-and-trade": (
        "Un sign-and-trade ocurre cuando un jugador firma con su equipo anterior y "
        "es traspasado como parte de una operacion coordinada."
    ),
    "extension": (
        "Una extension es una ampliacion de contrato acordada antes de que el acuerdo "
        "vigente expire, dentro de los limites del CBA."
    ),
    "player option": (
        "Una player option permite al jugador decidir si mantiene una temporada "
        "adicional de contrato o si sale al mercado."
    ),
    "team option": (
        "Una team option permite al equipo decidir si mantiene una temporada adicional "
        "del contrato de un jugador."
    ),
    "qualifying offer": (
        "Una qualifying offer es una oferta formal que puede permitir a un equipo "
        "mantener ciertos derechos sobre un jugador y convertirlo en restricted free agent."
    ),
    "bird rights": (
        "Bird rights son derechos que permiten a un equipo superar ciertos limites "
        "salariales para renovar a sus propios jugadores si se cumplen requisitos del CBA."
    ),
    "hard cap": (
        "Hard cap es una restriccion que impide a un equipo superar determinado "
        "limite salarial tras activar ciertas operaciones o excepciones."
    ),
    "apron": (
        "Un apron es un umbral salarial por encima del salary cap y relacionado con "
        "restricciones adicionales para equipos con mucho gasto."
    ),
    "tax apron": (
        "Tax apron es un umbral salarial vinculado al impuesto de lujo y a restricciones "
        "de construccion de plantilla."
    ),
    "basketball related income": (
        "Basketball Related Income, o BRI, agrupa ingresos relacionados con el negocio "
        "del baloncesto que el CBA usa para calculos economicos importantes."
    ),
    "bri": (
        "BRI significa Basketball Related Income: ingresos relacionados con el negocio "
        "del baloncesto usados en calculos economicos del CBA."
    ),
    "home court advantage": (
        "Home court advantage es la ventaja de jugar mas partidos de una serie en casa, "
        "normalmente concedida al equipo con mejor clasificacion o balance."
    ),
    "seed": (
        "Seed es la posicion de un equipo en la clasificacion para ordenar cruces de "
        "playoffs o play-in."
    ),
    "back-to-back": (
        "Un back-to-back es una secuencia de partidos jugados en dias consecutivos."
    ),
    "clutch time": (
        "Clutch time suele referirse a los minutos finales de un partido igualado, "
        "cuando las decisiones y posesiones tienen impacto especialmente alto."
    ),
    "challenge": (
        "El coach's challenge permite a un entrenador pedir revision arbitral de "
        "ciertas jugadas, sujeto a limites y condiciones de las reglas NBA."
    ),
    "coach's challenge": (
        "El coach's challenge es el mecanismo por el que un entrenador solicita "
        "revision arbitral de una jugada permitida por las reglas."
    ),
    "flagrant foul": (
        "Una flagrant foul es una falta con contacto innecesario o excesivo, que puede "
        "tener penalizaciones adicionales segun su gravedad."
    ),
    "technical foul": (
        "Una technical foul sanciona conductas o infracciones no necesariamente ligadas "
        "al contacto normal de juego, como protestas, retrasos o conducta antideportiva."
    ),
    "goaltending": (
        "Goaltending es una violacion relacionada con tocar el balon cuando esta en "
        "trayectoria descendente hacia el aro o sobre el cilindro, segun las reglas."
    ),
    "restricted area": (
        "Restricted area es el semicirculo bajo el aro que afecta a ciertas decisiones "
        "de carga/bloqueo en penetraciones."
    ),
    "shot clock": (
        "El shot clock es el reloj de posesion que limita el tiempo que un equipo tiene "
        "para intentar un tiro valido."
    ),
    "defensive three seconds": (
        "Defensive three seconds es una violacion que limita cuanto tiempo puede estar "
        "un defensor en la zona restringida sin defender activamente a un rival."
    ),
    "clear path foul": (
        "Clear path foul es una falta en una situacion de contraataque con camino claro "
        "hacia canasta, penalizada de forma especifica por las reglas NBA."
    ),
}

DOMAIN_GLOSSARY_ALIASES = {
    "convenio colectivo": ["cba", "collective bargaining agreement"],
    "negociacion colectiva": ["bargaining", "collective bargaining"],
    "negociación colectiva": ["bargaining", "collective bargaining"],
    "draft nba": ["draft"],
    "sorteo del draft": ["draft lottery", "lottery"],
    "loteria del draft": ["draft lottery", "lottery"],
    "novato": ["rookie"],
    "contrato rookie": ["rookie scale contract"],
    "contrato de novato": ["rookie scale contract"],
    "liga de desarrollo": ["g league"],
    "contrato dual": ["two-way contract"],
    "contrato two-way": ["two-way contract"],
    "temporada regular": ["regular season"],
    "play-in": ["play-in tournament"],
    "torneo play-in": ["play-in tournament"],
    "copa nba": ["nba cup", "in-season tournament"],
    "torneo de media temporada": ["nba cup", "in-season tournament"],
    "conferencia": ["conference"],
    "division": ["division"],
    "franquicia": ["franchise"],
    "comisionado": ["commissioner"],
    "traspaso": ["trade"],
    "waivers": ["waiver"],
    "corte de jugador": ["waiver"],
    "rescisión": ["buyout"],
    "rescision": ["buyout"],
    "agente libre restringido": ["restricted free agent"],
    "agente libre sin restricciones": ["unrestricted free agent"],
    "oferta cualificada": ["qualifying offer"],
    "opcion de jugador": ["player option"],
    "opcion de equipo": ["team option"],
    "extension de contrato": ["extension"],
    "derechos bird": ["bird rights"],
    "tope duro": ["hard cap"],
    "apron salarial": ["apron", "tax apron"],
    "ingresos relacionados con baloncesto": ["basketball related income", "bri"],
    "ventaja de campo": ["home court advantage"],
    "cabeza de serie": ["seed"],
    "partidos consecutivos": ["back-to-back"],
    "tiempo clutch": ["clutch time"],
    "challenge del entrenador": ["coach's challenge", "challenge"],
    "falta flagrante": ["flagrant foul"],
    "falta tecnica": ["technical foul"],
    "interferencia": ["goaltending"],
    "area restringida": ["restricted area"],
    "reloj de posesion": ["shot clock"],
    "tres segundos defensivos": ["defensive three seconds"],
    "falta de camino claro": ["clear path foul"],
}

FALLBACK_DEFINITION_EXCLUDED_TERMS = {
    "nba",
    "national basketball association",
    "cba",
    "collective bargaining agreement",
}

STOPWORDS = {
    "a",
    "an",
    "and",
    "according",
    "about",
    "al",
    "ante",
    "by",
    "con",
    "de",
    "del",
    "do",
    "does",
    "el",
    "en",
    "for",
    "in",
    "is",
    "la",
    "las",
    "los",
    "lo",
    "nba",
    "of",
    "por",
    "que",
    "rules",
    "rule",
    "segun",
    "según",
    "the",
    "to",
    "un",
    "una",
    "what",
}
