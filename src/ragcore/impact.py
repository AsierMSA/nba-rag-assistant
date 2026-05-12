"""Estimaciones ligeras de impacto ambiental por consulta.

No intenta auditar energia real: expone una aproximacion configurable para
comparar una consulta local pequena frente a un LLM frontier en cloud.
"""

from __future__ import annotations

from .config import (
    IMPACT_FRONTIER_LLM_WH_HIGH,
    IMPACT_FRONTIER_LLM_WH_LOW,
    IMPACT_FRONTIER_WATER_L_HIGH,
    IMPACT_FRONTIER_WATER_L_LOW,
    IMPACT_GRID_KG_CO2_PER_KWH,
    IMPACT_LOCAL_ACTIVE_WATTS,
    IMPACT_REMOTE_EMBED_WH,
    IMPACT_WATER_L_PER_KWH,
)
from .model_identity import is_google_embedding_model


def impact_assumptions() -> dict:
    return {
        "local_active_watts": IMPACT_LOCAL_ACTIVE_WATTS,
        "remote_embed_wh": IMPACT_REMOTE_EMBED_WH,
        "grid_kg_co2_per_kwh": IMPACT_GRID_KG_CO2_PER_KWH,
        "water_l_per_kwh": IMPACT_WATER_L_PER_KWH,
        "frontier_wh_low": IMPACT_FRONTIER_LLM_WH_LOW,
        "frontier_wh_high": IMPACT_FRONTIER_LLM_WH_HIGH,
        "frontier_water_l_low": IMPACT_FRONTIER_WATER_L_LOW,
        "frontier_water_l_high": IMPACT_FRONTIER_WATER_L_HIGH,
        "note": (
            "Estimacion orientativa. Los proveedores no siempre publican consumos "
            "por modelo, longitud y tipo de consulta; ajusta estas variables con "
            "mediciones reales."
        ),
    }


def estimate_query_impact(
    *,
    elapsed_seconds: float,
    retrieval_seconds: float,
    generation_seconds: float,
    embedding_model: str,
    used_api: bool = False,
) -> dict:
    compute_seconds = max(0.0, retrieval_seconds) + max(0.0, generation_seconds)
    if compute_seconds <= 0.0:
        compute_seconds = max(0.0, elapsed_seconds) * (0.15 if used_api else 0.35)

    local_wh = IMPACT_LOCAL_ACTIVE_WATTS * compute_seconds / 3600.0
    embedding_label = embedding_model.strip().lower()
    remote_embedding_wh = (
        IMPACT_REMOTE_EMBED_WH
        if is_google_embedding_model(embedding_model) or embedding_label.startswith("google:")
        else 0.0
    )
    total_wh = local_wh + remote_embedding_wh
    total_kwh = total_wh / 1000.0
    co2e_g = total_kwh * IMPACT_GRID_KG_CO2_PER_KWH * 1000.0
    water_l = total_kwh * IMPACT_WATER_L_PER_KWH

    frontier_low = min(IMPACT_FRONTIER_LLM_WH_LOW, IMPACT_FRONTIER_LLM_WH_HIGH)
    frontier_high = max(IMPACT_FRONTIER_LLM_WH_LOW, IMPACT_FRONTIER_LLM_WH_HIGH)
    frontier_water_low = min(IMPACT_FRONTIER_WATER_L_LOW, IMPACT_FRONTIER_WATER_L_HIGH)
    frontier_water_high = max(IMPACT_FRONTIER_WATER_L_LOW, IMPACT_FRONTIER_WATER_L_HIGH)

    saved_wh_low = max(0.0, frontier_low - total_wh)
    saved_wh_high = max(0.0, frontier_high - total_wh)
    saved_water_low = max(0.0, frontier_water_low - water_l)
    saved_water_high = max(0.0, frontier_water_high - water_l)
    saved_co2e_low = max(0.0, (frontier_low / 1000.0) * IMPACT_GRID_KG_CO2_PER_KWH * 1000.0 - co2e_g)
    saved_co2e_high = max(0.0, (frontier_high / 1000.0) * IMPACT_GRID_KG_CO2_PER_KWH * 1000.0 - co2e_g)

    return {
        "estimate": True,
        "local_active_seconds": round(compute_seconds, 3),
        "rag_wh": round(total_wh, 4),
        "local_wh": round(local_wh, 4),
        "remote_embedding_wh": round(remote_embedding_wh, 4),
        "co2e_g": round(co2e_g, 4),
        "water_l": round(water_l, 6),
        "frontier_wh_range": [round(frontier_low, 4), round(frontier_high, 4)],
        "frontier_water_l_range": [round(frontier_water_low, 6), round(frontier_water_high, 6)],
        "saved_wh_range": [round(saved_wh_low, 4), round(saved_wh_high, 4)],
        "saved_co2e_g_range": [round(saved_co2e_low, 4), round(saved_co2e_high, 4)],
        "saved_water_l_range": [round(saved_water_low, 6), round(saved_water_high, 6)],
        "assumptions": impact_assumptions(),
    }
