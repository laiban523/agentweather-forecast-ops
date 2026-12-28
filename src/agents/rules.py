"""Deterministic hazard rules and plain-text fallback templates.

Safety decisions are made HERE, never by the LLM. The LLM may only phrase an alert for
hazards this module has already detected; if it fails (or its text is rejected by the
auditor) the hard-coded templates below are published instead.

Forecast input: ``{metric: value}`` for the 24h-ahead values of the 8 columns
(units: US AQI, degC, mm/h, %, %, UV index, m/s, degrees).

Thresholds (each rule has up to three levels: advisory < warning < severe)
---------------------------------------------------------------------------
air_quality     US AQI          >=101 / >=151 / >=201   US EPA: unhealthy for sensitive groups /
                                                         unhealthy / very unhealthy
heat            heat index degC >=32 / >=39.4 / >=51     US NWS: caution / extreme caution / danger.
                                                         Heat index uses temperature AND humidity
                                                         (Rothfusz regression, applied from 26.7 degC).
cold            temperature     <=5 / <=0 / <=-5         cold / freezing / severe cold
heavy_rain      mm per hour     >=2.5 / >=7.6 / >=25     WMO: moderate / heavy / very heavy rain
rain_likely     rain probability>=70 (advisory only)     a probability alone is never a warning
high_humidity   humidity %      >=90 / >=95              muggy / oppressive
low_humidity    humidity %      <=25 / <=15              dry / very dry (airway and skin irritation)
uv              UV index        >=6 / >=8 / >=11         WHO: high / very high / extreme
wind            speed m/s       >=10.8 / >=17.2 / >=24.5 Beaufort 6 / 8 / 10: strong breeze / gale / storm

Wind direction is context only (never a hazard) and is shown as a compass point.
"""
from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from datetime import timedelta
from typing import Optional

from src import config

SEVERITY_RANK = {"advisory": 1, "warning": 2, "severe": 3}
SEVERITY_TITLE = {"advisory": "Advisory", "warning": "Warning", "severe": "Severe warning"}
AUDIENCES = ("public", "sensitive_groups", "outdoor_workers")
AUDIENCE_TITLE = {
    "public": "General public",
    "sensitive_groups": "Sensitive groups (children, elderly, asthma and heart conditions)",
    "outdoor_workers": "Outdoor workers",
}
PKT_OFFSET_H = 5      # Islamabad local time = UTC+5

DECIMALS = {
    "aqi": 0, "temperature_c": 1, "precipitation_mm": 2, "rain_probability_pct": 0,
    "humidity_pct": 0, "uv_index": 1, "wind_speed": 1, "wind_direction": 0, "heat_index_c": 1,
}
UNITS = {
    "aqi": "AQI", "temperature_c": "°C", "precipitation_mm": "mm/h", "rain_probability_pct": "%",
    "humidity_pct": "%", "uv_index": "", "wind_speed": "m/s", "wind_direction": "°", "heat_index_c": "°C",
}


@dataclass(frozen=True)
class Rule:
    hazard_id: str
    label: str
    value_key: str                    # forecast key (or derived key) the rule reads
    direction: str                    # "above": value >= threshold, "below": value <= threshold
    levels: tuple                     # ((severity, threshold), ...) from mildest to most severe
    standard: str


RULES = (
    Rule("air_quality", "Air quality", "aqi", "above",
         (("advisory", 101.0), ("warning", 151.0), ("severe", 201.0)), "US EPA AQI"),
    Rule("heat", "Heat", "heat_index_c", "above",
         (("advisory", 32.0), ("warning", 39.4), ("severe", 51.0)), "US NWS heat index"),
    Rule("cold", "Cold", "temperature_c", "below",
         (("advisory", 5.0), ("warning", 0.0), ("severe", -5.0)), "cold / freezing / severe cold"),
    Rule("heavy_rain", "Heavy rain", "precipitation_mm", "above",
         (("advisory", 2.5), ("warning", 7.6), ("severe", 25.0)), "WMO rain intensity"),
    Rule("rain_likely", "Rain likely", "rain_probability_pct", "above",
         (("advisory", 70.0),), "probability only, advisory level"),
    Rule("high_humidity", "High humidity", "humidity_pct", "above",
         (("advisory", 90.0), ("warning", 95.0)), "muggy / oppressive"),
    Rule("low_humidity", "Very dry air", "humidity_pct", "below",
         (("advisory", 25.0), ("warning", 15.0)), "dry / very dry"),
    Rule("uv", "UV exposure", "uv_index", "above",
         (("advisory", 6.0), ("warning", 8.0), ("severe", 11.0)), "WHO UV index"),
    Rule("wind", "Strong wind", "wind_speed", "above",
         (("advisory", 10.8), ("warning", 17.2), ("severe", 24.5)), "Beaufort scale"),
)
RULES_BY_ID = {r.hazard_id: r for r in RULES}


@dataclass(frozen=True)
class Hazard:
    hazard_id: str
    label: str
    metric: str
    severity: str
    value: float
    threshold: float
    unit: str
    direction: str
    standard: str

    @property
    def rank(self) -> int:
        return SEVERITY_RANK[self.severity]

    def to_dict(self) -> dict:
        return asdict(self)


# --------------------------------------------------------------------------- helpers
def _finite(value) -> bool:
    try:
        return value is not None and math.isfinite(float(value))
    except (TypeError, ValueError):
        return False


def heat_index_c(temperature_c: float, humidity_pct: float) -> float:
    """Feels-like temperature (Rothfusz regression used by the US NWS). Below 26.7 degC it is
    simply the air temperature; it is never reported lower than the air temperature."""
    t_f = float(temperature_c) * 9.0 / 5.0 + 32.0
    if t_f < 80.0:
        return float(temperature_c)
    r = min(max(float(humidity_pct), 0.0), 100.0)
    hi = (-42.379 + 2.04901523 * t_f + 10.14333127 * r - 0.22475541 * t_f * r
          - 0.00683783 * t_f ** 2 - 0.05481717 * r ** 2 + 0.00122874 * t_f ** 2 * r
          + 0.00085282 * t_f * r ** 2 - 0.00000199 * t_f ** 2 * r ** 2)
    return max(float(temperature_c), (hi - 32.0) * 5.0 / 9.0)


def with_derived(forecast: dict) -> dict:
    out = dict(forecast)
    if _finite(out.get("temperature_c")) and _finite(out.get("humidity_pct")):
        out["heat_index_c"] = heat_index_c(out["temperature_c"], out["humidity_pct"])
    return out


def fmt(key: str, value) -> str:
    if not _finite(value):
        return "n/a"
    return f"{float(value):.{DECIMALS.get(key, 1)}f}"


def compass(degrees: float) -> str:
    names = ("north", "north-east", "east", "south-east", "south", "south-west", "west", "north-west")
    return names[int(((float(degrees) % 360.0) + 22.5) // 45) % 8]


def local_time_text(ts) -> str:
    """'2026-12-29 14:00 UTC (19:00 PKT)'"""
    ts = ts.tz_convert("UTC") if getattr(ts, "tzinfo", None) is not None else ts
    local = ts + timedelta(hours=PKT_OFFSET_H)
    return f"{ts:%Y-%m-%d %H:%M} UTC ({local:%H:%M} PKT)"


# --------------------------------------------------------------------------- evaluation
def evaluate_forecast(forecast: dict) -> list:
    """All hazards triggered by one 24h forecast, most severe first. Missing or non-finite
    values are skipped (a metric we could not forecast never raises or hides an alert)."""
    values = with_derived(forecast)
    found = []
    for rule in RULES:
        value = values.get(rule.value_key)
        if not _finite(value):
            continue
        value = float(value)
        hit = None
        for severity, threshold in rule.levels:
            met = value >= threshold if rule.direction == "above" else value <= threshold
            if met:
                hit = (severity, threshold)
        if hit:
            metric = "temperature_c" if rule.value_key == "heat_index_c" else rule.value_key
            found.append(Hazard(rule.hazard_id, rule.label, metric, hit[0], value, hit[1],
                                UNITS.get(rule.value_key, ""), rule.direction, rule.standard))
    return sorted(found, key=lambda h: (-h.rank, h.hazard_id))


def hazard_signature(hazards: list) -> str:
    """Stable id of 'which hazards at which severity'; a change means a NEW alert."""
    return "|".join(sorted(f"{h.hazard_id}:{h.severity}" for h in hazards))


def top_severity(hazards: list) -> Optional[str]:
    return max((h.severity for h in hazards), key=lambda s: SEVERITY_RANK[s]) if hazards else None


def grounding_numbers(forecast: dict, hazards: list) -> list:
    """Every number an alert or report is allowed to quote: the forecast values, the derived
    heat index, the thresholds of the triggered hazards, and the 24h horizon."""
    values = with_derived(forecast)
    allowed = [float(v) for v in values.values() if _finite(v)]
    allowed += [float(h.threshold) for h in hazards]
    allowed += [float(config.HORIZON_HOURS)]
    return allowed


def facts_lines(forecast: dict, hazards: list) -> list:
    """Plain facts block shared by the LLM prompts and the templates."""
    values = with_derived(forecast)
    lines = []
    for key in ("aqi", "temperature_c", "heat_index_c", "precipitation_mm", "rain_probability_pct",
                "humidity_pct", "uv_index", "wind_speed"):
        if _finite(values.get(key)):
            unit = UNITS.get(key, "")
            name = {"heat_index_c": "heat index (feels-like)"}.get(key, key)
            lines.append(f"- {name}: {fmt(key, values[key])} {unit}".rstrip())
    if _finite(values.get("wind_direction")):
        lines.append(f"- wind direction: {fmt('wind_direction', values['wind_direction'])}° ({compass(values['wind_direction'])})")
    for h in hazards:
        cmp_ = "at or above" if h.direction == "above" else "at or below"
        lines.append(f"- HAZARD {h.hazard_id} [{SEVERITY_TITLE[h.severity]}]: value {fmt(h.metric, h.value)} "
                     f"{h.unit} is {cmp_} the {h.threshold:g} threshold ({h.standard})".replace("  ", " "))
    return lines


# --------------------------------------------------------------------------- guidance
GUIDANCE = {
    "air_quality": {
        "public": "Limit long or strenuous time outdoors and keep windows closed when the air is worst.",
        "sensitive_groups": "Stay indoors where possible, keep medication to hand, and wear a well-fitted N95 mask if you must go out.",
        "outdoor_workers": "Reduce heavy exertion outdoors, take breaks in clean indoor air, and wear an N95 mask.",
    },
    "heat": {
        "public": "Drink water regularly, avoid the midday sun and never leave anyone in a parked car.",
        "sensitive_groups": "Stay in cool, ventilated rooms, check on elderly neighbours and watch for dizziness or confusion.",
        "outdoor_workers": "Schedule heavy work for the cooler hours, take shaded rest breaks and drink water often.",
    },
    "cold": {
        "public": "Dress in layers and protect pipes and plants from the cold.",
        "sensitive_groups": "Keep rooms warm, limit time outside and check on elderly neighbours.",
        "outdoor_workers": "Wear insulated, waterproof layers and take warm breaks.",
    },
    "heavy_rain": {
        "public": "Expect slippery roads and waterlogging; allow extra travel time and avoid flooded streets and nullahs.",
        "sensitive_groups": "Avoid travelling in heavy rain and keep essentials and medicines within reach.",
        "outdoor_workers": "Secure tools and materials, avoid work near drains, slopes and electrical equipment.",
    },
    "rain_likely": {
        "public": "Carry an umbrella or rain jacket.",
        "sensitive_groups": "Plan outings around the rain and keep warm and dry.",
        "outdoor_workers": "Cover equipment and plan for wet conditions.",
    },
    "high_humidity": {
        "public": "Expect muggy conditions; drink water and keep rooms ventilated.",
        "sensitive_groups": "Avoid exertion in humid weather and use fans or air conditioning.",
        "outdoor_workers": "Take more frequent breaks; sweat evaporates slowly in humid air.",
    },
    "low_humidity": {
        "public": "The air will be very dry; drink water and use moisturiser.",
        "sensitive_groups": "Dry air can irritate airways and eyes; keep indoor air moist if you can.",
        "outdoor_workers": "Drink water often and protect your skin and eyes from dust.",
    },
    "uv": {
        "public": "Use sunscreen, a hat and sunglasses, and seek shade around midday.",
        "sensitive_groups": "Keep children and anyone with sensitive skin out of direct sun at midday.",
        "outdoor_workers": "Wear long sleeves and a wide-brimmed hat, apply sunscreen and rest in the shade.",
    },
    "wind": {
        "public": "Secure loose items outdoors and take care when driving or walking in the open.",
        "sensitive_groups": "Stay indoors during the strongest gusts, particularly if dust triggers asthma.",
        "outdoor_workers": "Avoid work at height and with cranes or scaffolding, and secure materials.",
    },
}


def _hazard_sentence(h: Hazard) -> str:
    cmp_ = "at or above" if h.direction == "above" else "at or below"
    unit = f" {h.unit}" if h.unit else ""
    return f"{h.label.lower()} {fmt(h.metric, h.value)}{unit} ({cmp_} {h.threshold:g})"


# --------------------------------------------------------------------------- fallback templates
def template_alert(forecast: dict, hazards: list, target_time=None) -> dict:
    """Plain-text alert for the three audiences. Used when Groq fails or the auditor rejects
    its text. Quotes only the forecast and threshold numbers."""
    if not hazards:
        return {}
    level = SEVERITY_TITLE[top_severity(hazards)]
    when = f" for {local_time_text(target_time)}" if target_time is not None else ""
    summary = "; ".join(_hazard_sentence(h) for h in hazards)
    alert = {}
    for audience in AUDIENCES:
        advice = " ".join(GUIDANCE[h.hazard_id][audience] for h in hazards[:3])
        alert[audience] = f"{level} for {config.CITY}{when}: {summary}. {advice}"
    return alert


def template_report(forecast: dict, hazards: list, issued_for=None, alert: Optional[dict] = None) -> str:
    """Plain-text weather report used when Groq fails."""
    values = with_derived(forecast)
    when = local_time_text(issued_for) if issued_for is not None else "the next 24 hours"
    parts = [f"{config.CITY} weather outlook for {when}."]
    if _finite(values.get("temperature_c")):
        sentence = f"Temperature is forecast at {fmt('temperature_c', values['temperature_c'])} °C"
        if _finite(values.get("humidity_pct")):
            sentence += f" with humidity near {fmt('humidity_pct', values['humidity_pct'])}%"
        parts.append(sentence + ".")
    if _finite(values.get("precipitation_mm")) or _finite(values.get("rain_probability_pct")):
        rain = []
        if _finite(values.get("rain_probability_pct")):
            rain.append(f"a {fmt('rain_probability_pct', values['rain_probability_pct'])}% chance of rain")
        if _finite(values.get("precipitation_mm")):
            rain.append(f"{fmt('precipitation_mm', values['precipitation_mm'])} mm of rain per hour")
        parts.append("Expect " + " with ".join(rain) + ".")
    if _finite(values.get("wind_speed")):
        direction = ""
        if _finite(values.get("wind_direction")):
            direction = f" from the {compass(values['wind_direction'])}"
        parts.append(f"Wind is forecast at {fmt('wind_speed', values['wind_speed'])} m/s{direction}.")
    if _finite(values.get("aqi")):
        parts.append(f"The US AQI is forecast at {fmt('aqi', values['aqi'])}.")
    if _finite(values.get("uv_index")):
        parts.append(f"The UV index is forecast at {fmt('uv_index', values['uv_index'])}.")
    if hazards:
        level = SEVERITY_TITLE[top_severity(hazards)].lower()
        parts.append(f"Active {level}: " + "; ".join(_hazard_sentence(h) for h in hazards) + ".")
    else:
        parts.append("No weather or air quality hazards are forecast.")
    return " ".join(parts)
