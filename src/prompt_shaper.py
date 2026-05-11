from src.schema import Scenario
from src.reward import RewardResult


# ─────────────────────────────────────────────────────────────────────────────
# PROMPT SHAPER
#
# Takes the reward result + previous scenario and builds the user_request
# string for the next call to generate_scenario(). This is where the
# reward signal becomes a concrete generation instruction.
# ─────────────────────────────────────────────────────────────────────────────

class PromptShaper:

    def build(self, previous: Scenario, reward: RewardResult) -> str:
        """
        Constructs the next-iteration user_request string.

        The prompt has three layers:
          1. Continuity   — keep the same setting and core actors
          2. Escalation   — directive-driven changes based on reward gaps
          3. Delta rule   — always add at least one new threat element
        """
        directive_block = "\n".join(
            f"  - {d}" for d in reward.directives
        )

        prompt = (
            f"Generate a follow-up security scenario that continues and escalates "
            f"the previous scenario called '{previous.name}'.\n\n"

            f"CONTINUITY — preserve these elements from the previous scenario:\n"
            f"  - Environment: {previous.environment.name}, {previous.environment.time_of_day}\n"
            f"  - Key areas: {', '.join(previous.environment.key_areas)}\n"
            f"  - Bad actor type: {previous.bad_actor.type} "
            f"with motivation: {previous.bad_actor.motivation}\n"
            f"  - Existing entities: {', '.join(e.id for e in previous.entities)}\n\n"

            f"ESCALATION — apply ALL of the following changes based on sim feedback:\n"
            f"{directive_block}\n\n"

            f"DELTA RULE — you MUST introduce at least one element not present before:\n"
            f"  Choose one or more: new entry point, additional bad actor, new sensor type, "
            f"secondary objective, environmental hazard, or communications jamming.\n\n"

            f"Overall reward score from previous run: {reward.components.overall:.2f}/1.0 "
            f"(verdict: {reward.verdict}). "
            f"The next scenario should be meaningfully harder."
        )

        return prompt
