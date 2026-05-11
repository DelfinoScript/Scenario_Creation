import json
from dataclasses import asdict
from src.generator import generate_scenario
from src.reward import RewardFunction, ScenarioOutcome
from src.prompt_shaper import PromptShaper

rf     = RewardFunction()
shaper = PromptShaper()

# ── Iteration 1: base scenario ────────────────────────────────────────────────

scenario = generate_scenario(
    user_request="Generate an insider threat scenario at a high-security research lab at night.",
    xml_path="scenarios/lab_insider_threat_v1.xml",
    threat_level="high",
    force_regenerate=True,
)
print(json.dumps(asdict(scenario), indent=2))

# ── Third-party sim runs scenario — plug in its real output here ──────────────
#
# Replace these values with whatever your sim actually returns after running
# the scenario above. All percentages are 0.0–1.0 floats.

outcome_v1 = ScenarioOutcome(
    scenario_name=scenario.name,
    weapons_fired_pct=0.2,           # how much of the bad actor's arsenal was used
    objectives_completed_pct=0.3,    # fraction of bad actor objectives achieved
    time_to_detection_minutes=4.0,   # minutes until bad actor was spotted (-1 = never)
    entities_destroyed_pct=0.1,      # fraction of guards/systems neutralized
    sensors_triggered_pct=0.8,       # fraction of sensors that fired
    defender_response_pct=0.9,       # fraction of defenders who responded
    containment_achieved=True,       # was the bad actor ultimately stopped?
)

# ── Score the outcome and shape the next prompt ───────────────────────────────

reward_v1    = rf.score(outcome_v1)
next_request = shaper.build(previous=scenario, reward=reward_v1)

print("\n[NEXT PROMPT]\n", next_request)

# ── Iteration 2: escalated scenario ──────────────────────────────────────────

scenario_v2 = generate_scenario(
    user_request=next_request,
    xml_path="scenarios/lab_insider_threat_v2.xml",
    threat_level="high",
    force_regenerate=True,
)
print(json.dumps(asdict(scenario_v2), indent=2))

# ── To keep looping, repeat the pattern: ─────────────────────────────────────
#cenarioOutcome(scenario_name=scenario_v2.name, ...)
# reward_v2  = rf.score(outcome_v2)
# next_request = shaper.build(previous=scenario_v2, reward=reward_v2)
# scenario_v3 = generate_scenario(next_request, xml_path="scenarios/...v3.xml", ...)