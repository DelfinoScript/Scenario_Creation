from dataclasses import dataclass, field
from typing import Dict, List, Optional


# ─────────────────────────────────────────────────────────────────────────────
# This is what the third-party sim hands back to you.
# All values are 0.0–1.0 percentages representing how much of that
# event category actually occurred during the simulation run.
# ─────────────────────────────────────────────────────────────────────────────

@dataclass
class ScenarioOutcome:
    scenario_name: str

    # Bad actor performance
    weapons_fired_pct: float          # 0.0 = no shots fired, 1.0 = all weapons discharged
    objectives_completed_pct: float   # fraction of bad actor objectives achieved
    time_to_detection_minutes: float  # how long before bad actor was spotted (-1 = never)
    entities_destroyed_pct: float     # fraction of entities (guards, systems) neutralized

    # Defender performance
    sensors_triggered_pct: float      # fraction of sensors that actually fired
    defender_response_pct: float      # fraction of defenders who responded appropriately
    containment_achieved: bool        # was the bad actor ultimately stopped?

    # Optional extras your sim may or may not provide
    extra: Dict[str, float] = field(default_factory=dict)


# ─────────────────────────────────────────────────────────────────────────────
# REWARD COMPONENTS
#
# Breaking the reward into named components lets you inspect WHAT drove the
# score, not just what the final number was. This is what shapes the next prompt.
# ─────────────────────────────────────────────────────────────────────────────

@dataclass
class RewardComponents:
    threat_pressure: float      # did the bad actor actually apply pressure?
    defender_challenge: float   # were defenders pushed hard enough?
    scenario_completion: float  # did things play out fully vs stalling?
    evasion_success: float      # did the bad actor evade detection meaningfully?
    overall: float              # weighted composite of the above


@dataclass
class RewardResult:
    outcome: ScenarioOutcome
    components: RewardComponents
    verdict: str                # "too_easy" | "well_balanced" | "too_hard"
    directives: List[str]       # plain-English instructions for the next scenario


# ─────────────────────────────────────────────────────────────────────────────
# REWARD FUNCTION
#
# Scores a simulation outcome and decides what the next scenario needs more of.
# Thresholds are tunable — adjust to match your sim's typical output range.
# ─────────────────────────────────────────────────────────────────────────────

class RewardFunction:

    # How much each component contributes to the overall score.
    WEIGHTS = {
        "threat_pressure":     0.30,
        "defender_challenge":  0.25,
        "scenario_completion": 0.25,
        "evasion_success":     0.20,
    }

    # Verdict thresholds — tune these based on your sim's output range.
    TOO_EASY_THRESHOLD = 0.35   # scenario was trivially resolved
    TOO_HARD_THRESHOLD = 0.80   # bad actor dominated with no resistance

    def score(self, outcome: ScenarioOutcome) -> RewardResult:
        components = self._compute_components(outcome)
        verdict    = self._compute_verdict(components.overall, outcome)
        directives = self._compute_directives(components, outcome, verdict)

        print(f"[REWARD] Overall: {components.overall:.2f} | Verdict: {verdict}")
        for d in directives:
            print(f"  → {d}")

        return RewardResult(
            outcome=outcome,
            components=components,
            verdict=verdict,
            directives=directives,
        )

    def _compute_components(self, o: ScenarioOutcome) -> RewardComponents:
        # How aggressively did the bad actor act?
        threat_pressure = (o.weapons_fired_pct * 0.5 + o.entities_destroyed_pct * 0.5)

        # How much did defenders get genuinely tested?
        # High sensor trigger + high response = defenders were active.
        # We invert containment: if bad actor was contained easily, challenge was lower.
        containment_penalty = 0.3 if o.containment_achieved else 0.0
        defender_challenge  = max(
            0.0,
            (o.sensors_triggered_pct * 0.5 + o.defender_response_pct * 0.5) - containment_penalty
        )

        # Did the scenario run to meaningful completion?
        # A scenario that ends in 2 minutes with everything resolved wasn't complex enough.
        scenario_completion = o.objectives_completed_pct

        # Did the bad actor stay hidden long enough to matter?
        # Normalize detection time: 0 = caught immediately, 1 = never caught (30+ min = max).
        if o.time_to_detection_minutes < 0:
            evasion_success = 1.0
        else:
            evasion_success = min(o.time_to_detection_minutes / 30.0, 1.0)

        overall = (
            threat_pressure     * self.WEIGHTS["threat_pressure"]    +
            defender_challenge  * self.WEIGHTS["defender_challenge"]  +
            scenario_completion * self.WEIGHTS["scenario_completion"] +
            evasion_success     * self.WEIGHTS["evasion_success"]
        )

        return RewardComponents(
            threat_pressure=round(threat_pressure, 3),
            defender_challenge=round(defender_challenge, 3),
            scenario_completion=round(scenario_completion, 3),
            evasion_success=round(evasion_success, 3),
            overall=round(overall, 3),
        )

    def _compute_verdict(self, overall: float, o: ScenarioOutcome) -> str:
        if overall < self.TOO_EASY_THRESHOLD:
            return "too_easy"
        if overall > self.TOO_HARD_THRESHOLD:
            return "too_hard"
        return "well_balanced"

    def _compute_directives(
        self,
        c: RewardComponents,
        o: ScenarioOutcome,
        verdict: str,
    ) -> List[str]:
        """
        Converts reward component gaps into concrete English directives.
        These get injected directly into the next generation prompt.
        """
        directives = []

        if verdict == "too_easy":
            directives.append(
                "The previous scenario was resolved too easily. "
                "Increase overall complexity and threat severity."
            )

        if verdict == "too_hard":
            directives.append(
                "The previous scenario was overwhelming for defenders. "
                "Add more credible detection opportunities and defender resources."
            )

        # Component-specific directives
        if c.threat_pressure < 0.4:
            directives.append(
                "The bad actor applied minimal pressure. "
                "Add more aggressive malicious actions and give them additional weapons or capabilities."
            )

        if c.evasion_success < 0.3:
            directives.append(
                "The bad actor was detected almost immediately. "
                "Introduce blind spots, disabled sensors, or a more convincing cover story."
            )

        if c.evasion_success > 0.85:
            directives.append(
                "The bad actor evaded all detection. "
                "Add at least one plausible detection vector or a sensor the bad actor must bypass."
            )

        if c.defender_challenge < 0.3:
            directives.append(
                "Defenders were barely tested. "
                "Increase the number and variety of simultaneous threat actions."
            )

        if c.scenario_completion < 0.4:
            directives.append(
                "The bad actor achieved very few objectives. "
                "Simplify their entry method or give them better knowledge of the layout."
            )

        if o.entities_destroyed_pct > 0.7 and not o.containment_achieved:
            directives.append(
                "Mass entity destruction occurred with no containment. "
                "Add a failsafe: a lockdown trigger, backup alarm, or off-site alert system."
            )

        if not directives:
            directives.append(
                "The scenario was well-balanced. "
                "Escalate complexity by adding a second bad actor or a secondary objective."
            )

        return directives
