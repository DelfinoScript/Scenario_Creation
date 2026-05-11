import os
import xml.etree.ElementTree as ET
from transformers import AutoTokenizer, AutoModelForCausalLM

from src.schema import Scenario, Environment, Entity, Objective, BadActor, PhysicalWeapon, Sensor


# ─────────────────────────────────────────────────────────────────────────────
# MODEL REGISTRY
#
# A simple lookup table mapping friendly shorthand names to their full
# HuggingFace model IDs. If you want to swap models, just change MODEL_NAME
# to one of the keys below or pass in a raw HF model ID string directly.
#
#   "phi3 Microsoft"     - microsoft/Phi-3-mini-4k-instruct        no login needed
#   "mistral"  - mistralai/Mistral-7B-Instruct-v0.3      no login needed
#   "llama"    - meta-llama/Meta-Llama-3.1-8B-Instruct   needs HF token
# ─────────────────────────────────────────────────────────────────────────────

MODEL_REGISTRY = {
    "phi3":    "microsoft/Phi-3-mini-4k-instruct",
    "mistral": "mistralai/Mistral-7B-Instruct-v0.3",
    "llama":   "meta-llama/Meta-Llama-3.1-8B-Instruct",
}

# Changes this to swap models. Use a registry key OR a raw HF model ID.
MODEL_NAME = "phi3"

# Set your HuggingFace token here if you're using a gated model (llama, gemma).
# Leave it as None for models that don't require authentication.
HF_TOKEN: str | None = None


def _resolve_model_name(name: str) -> str:
    """
    Translates a short model alias (e.g. "phi3") into its full HuggingFace ID.
    If the name isn't in the registry, it's returned as-is — useful if you're
    passing a raw model path directly.
    """
    return MODEL_REGISTRY.get(name, name)


def _load_model(model_id: str):
    """
    Downloads and initializes the tokenizer and model weights from HuggingFace.
    If HF_TOKEN is set, it logs in first (required for gated/private models).
    The model is loaded with automatic dtype selection to match available hardware.
    """
    if HF_TOKEN:
        from huggingface_hub import login
        login(token=HF_TOKEN)
        print(f"[INFO] Logged in to HuggingFace Hub.")

    print(f"[INFO] Loading model: {model_id}")
    tokenizer = AutoTokenizer.from_pretrained(model_id)
    model = AutoModelForCausalLM.from_pretrained(model_id, torch_dtype="auto")
    print(f"[INFO] Model loaded.")
    return tokenizer, model


# Load everything at module level so we only pay the startup cost once.
_MODEL_ID = _resolve_model_name(MODEL_NAME)
tokenizer, model = _load_model(_MODEL_ID)


# ─────────────────────────────────────────────────────────────────────────────
# THREAT LEVEL PRESETS
#
# Each threat level controls two things:
#   1. What the model is instructed to generate for the bad actor's weapons.
#   2. How the model samples its output (greedy for "low", stochastic for others).
#
# The weapon_example gives the model a concrete XML pattern to copy, which
# dramatically reduces formatting errors compared to describing it in prose.
# ─────────────────────────────────────────────────────────────────────────────

THREAT_LEVELS = {
    "low": {
        "description": (
            "The bad actor has NO physical weapons. "
            "Output an empty <physical_weapons/> tag."
        ),
        "weapon_example": "<!-- no weapon -->",
        # Greedy decoding — faster and deterministic, fine for simple outputs.
        "do_sample": False,
        "temperature": None,
    },
    "medium": {
        "description": (
            "The bad actor MUST carry at least one NON-LETHAL weapon "
            "(e.g. Taser, baton, pepper spray). "
            "You MUST output a <weapon> block inside <physical_weapons> "
            "with <lethality>non-lethal</lethality>. "
            "Do NOT leave <physical_weapons> empty."
        ),
        "weapon_example": (
            "<weapon>"
            "<name>Taser</name>"
            "<lethality>non-lethal</lethality>"
            "<concealed>true</concealed>"
            "<description>compact stun gun hidden in jacket</description>"
            "</weapon>"
        ),
        # Sampling enabled with moderate temperature for some creative variety.
        "do_sample": True,
        "temperature": 0.7,
    },
    "high": {
        "description": (
            "The bad actor MUST carry at least one LETHAL weapon. "
            "You MUST output a <weapon> block inside <physical_weapons> "
            "with <lethality>lethal</lethality> and a real weapon name "
            "such as Pistol, Knife, or Rifle. "
            "Do NOT leave <physical_weapons> empty."
        ),
        "weapon_example": (
            "<weapon>"
            "<name>Pistol</name>"
            "<lethality>lethal</lethality>"
            "<concealed>true</concealed>"
            "<description>9mm semi-automatic, suppressed, holstered under jacket</description>"
            "</weapon>"
        ),
        # Higher temperature gives the model more latitude for varied outputs.
        "do_sample": True,
        "temperature": 0.9,
    },
}


# ─────────────────────────────────────────────────────────────────────────────
# 1. Prompt Builder
#
# Constructs the full chat-style prompt that gets sent to the model.
# We use apply_chat_template here instead of hand-rolling the format string,
# because different model families (Phi, Mistral, Llama, Gemma...) each have
# their own special tokens and roles — the tokenizer knows how to handle them.
# ─────────────────────────────────────────────────────────────────────────────

def build_prompt(user_request: str, threat_level: str = "low") -> str:
    level = THREAT_LEVELS.get(threat_level, THREAT_LEVELS["low"])

    # The system message sets the model's persona and hard constraints.
    # Being explicit about "no markdown fences" and "no preamble" is important
    # because many instruction-tuned models love to wrap their output in ```xml.
    system_msg = (
        "You are a security scenario generator. "
        "You output ONLY valid XML with no explanation, preamble, or markdown fences. "
        f"Threat level: {threat_level.upper()}. "
        f"Weapon rule: {level['description']}"
    )

    # The user message includes the full XML schema the model should populate,
    # plus a filled-in weapon example for the chosen threat level. Giving the
    # model a literal example to copy consistently outperforms abstract rules.
    user_msg = f"""Generate a security scenario as valid XML. Respond ONLY with the XML block.

Weapon rule (MANDATORY): {level['description']}
Weapon example — copy this pattern exactly inside <physical_weapons>:
{level['weapon_example']}

Use this exact XML structure:
<scenario>
  <name>...</name>
  <description>...</description>
  <environment>
    <name>...</name>
    <time_of_day>...</time_of_day>
    <weather>...</weather>
    <key_areas>
      <area>...</area>
    </key_areas>
  </environment>
  <entities>
    <entity>
      <id>...</id>
      <type>...</type>
      <role>...</role>
      <location>...</location>
      <capabilities>
        <capability>...</capability>
      </capabilities>
    </entity>
  </entities>
  <objectives>
    <objective>
      <id>...</id>
      <side>...</side>
      <description>...</description>
      <success_conditions>
        <condition>...</condition>
      </success_conditions>
    </objective>
  </objectives>
  <bad_actor>
    <id>...</id>
    <type>...</type>
    <motivation>...</motivation>
    <entry_method>...</entry_method>
    <malicious_actions>
      <action>...</action>
    </malicious_actions>
    <location>...</location>
    <capabilities>
      <capability>...</capability>
    </capabilities>
    <physical_weapons>
      <!-- GENERATE YOUR WEAPON HERE following the weapon example above -->
    </physical_weapons>
    <sensors>
      <sensor>
        <id>...</id>
        <type>motion_detector OR camera OR alarm OR other</type>
        <location>...</location>
        <active>true OR false</active>
        <description>...</description>
      </sensor>
    </sensors>
  </bad_actor>
</scenario>

Request: {user_request}"""

    messages = [
        {"role": "system", "content": system_msg},
        {"role": "user",   "content": user_msg},
    ]

    # apply_chat_template handles the model-specific formatting automatically.
    # add_generation_prompt=True appends the assistant turn opener so the model
    # knows to start generating its response immediately.
    return tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True,
    )


# ─────────────────────────────────────────────────────────────────────────────
# 2. Model Inference (internal)
#
# Tokenizes the prompt, runs a forward pass, and decodes just the new tokens.
# Context window management is handled here — we clamp max_new_tokens if the
# prompt is already eating into the available budget.
# ─────────────────────────────────────────────────────────────────────────────

def _run_model(user_request: str, threat_level: str = "low") -> str:
    prompt = build_prompt(user_request, threat_level)
    inputs = tokenizer(prompt, return_tensors="pt")

    prompt_token_count = inputs["input_ids"].shape[1]
    print(f"[DEBUG] Prompt tokens: {prompt_token_count}")

    # Budget management: reserve enough room for a complete XML response.
    max_new = 1200
    model_ctx = 4096
    total = prompt_token_count + max_new
    if total > model_ctx:
        max_new = model_ctx - prompt_token_count - 50
        print(f"[WARN] Clamping max_new_tokens to {max_new} to fit context window.")

    # If the prompt itself is already too long, bail early rather than silently
    # generating garbage due to truncation on the input side.
    if prompt_token_count > 3500:
        raise ValueError(
            f"Prompt is too long ({prompt_token_count} tokens). "
            "Shorten the user request or the prompt template."
        )

    level = THREAT_LEVELS.get(threat_level, THREAT_LEVELS["low"])

    # Build generation kwargs, only adding temperature when sampling is on.
    # Some models error if temperature is passed with do_sample=False.
    generate_kwargs = dict(
        **inputs,
        max_new_tokens=max_new,
        eos_token_id=tokenizer.eos_token_id,
        pad_token_id=tokenizer.eos_token_id,  # suppresses the padding warning
        do_sample=level["do_sample"],
    )
    if level["do_sample"] and level["temperature"] is not None:
        generate_kwargs["temperature"] = level["temperature"]

    outputs = model.generate(**generate_kwargs)

    # Slice off the prompt tokens so we only decode what the model actually wrote.
    input_length = inputs["input_ids"].shape[1]
    new_tokens = outputs[0][input_length:]
    decoded = tokenizer.decode(new_tokens, skip_special_tokens=True)

    # Some models emit the opening <scenario> tag themselves; guard against
    # accidentally duplicating it when we prepend it below.
    if decoded.lstrip().startswith("<scenario>"):
        result = decoded
    else:
        result = "<scenario>" + decoded

    print(f"[DEBUG] Model output (first 500 chars):\n{result[:500]}\n")
    print(f"[DEBUG] Total output length: {len(result)} chars, {len(new_tokens)} new tokens")
    return result


# ─────────────────────────────────────────────────────────────────────────────
# 3. Truncation Recovery
#
# When a model runs out of tokens mid-output it leaves the XML half-open, which
# makes ET.fromstring() blow up. This function detects that situation and
# surgically appends the missing closing tags in reverse stack order.
#
# It's not perfect for badly mangled output, but it handles the common case of
# a clean truncation cleanly and avoids discarding an otherwise good response.
# ─────────────────────────────────────────────────────────────────────────────

def _recover_truncated_xml(text: str) -> str:
    # If the output is already complete, nothing to do or fix in general
    if "</scenario>" in text:
        return text

    start = text.find("<scenario>")
    if start == -1:
        raise ValueError("No <scenario> opening tag found.")

    fragment = text[start:]
    print("[WARN] Output was truncated — attempting XML recovery...")

    import re
    # Walk every XML tag in order, maintaining a stack of open tags.
    # A closing tag pops the stack; an opening tag pushes onto it.
    tag_stack = []
    for m in re.finditer(r"<(/?)(\w[\w\-]*)(?:\s[^>]*)?>", fragment):
        closing, tag = m.group(1), m.group(2)
        if closing:
            if tag_stack and tag_stack[-1] == tag:
                tag_stack.pop()
        else:
            tag_stack.append(tag)

    # Whatever's left on the stack represents tags that were never closed.
    closing_tags = "".join(f"</{t}>" for t in reversed(tag_stack))
    recovered = fragment.rstrip() + closing_tags
    print(f"[DEBUG] Appended closing tags: {closing_tags}")
    return recovered


# ─────────────────────────────────────────────────────────────────────────────
# 4. Post-processing Patches
#
# Small fixes for known model quirks that don't warrant a full retry.
# Patching here is faster than burning an entire generation slot on something
# that can be corrected with a regex in milliseconds.
# ─────────────────────────────────────────────────────────────────────────────

def _patch_name_tags(xml_text: str) -> str:
    """
    Phi-3 occasionally outputs <n>...</n> instead of <name>...</name>.
    This replaces them before we attempt to parse the XML.
    """
    import re
    patched = re.sub(r"<n>", "<name>", xml_text)
    patched = re.sub(r"</n>", "</name>", patched)
    if patched != xml_text:
        print("[WARN] Patched <n> → <name> tags in model output.")
    return patched


def _strip_markdown_fences(text: str) -> str:
    """
    Some instruction-tuned models wrap their output in ```xml ... ``` fences
    even when explicitly told not to. Strip those out before parsing.
    """
    import re
    cleaned = re.sub(r"```(?:xml)?\s*", "", text)
    cleaned = re.sub(r"```", "", cleaned)
    if cleaned != text:
        print("[WARN] Stripped markdown code fences from model output.")
    return cleaned


# ─────────────────────────────────────────────────────────────────────────────
# 5. Weapon Validation
#
# After parsing the XML into a Scenario object, we verify that the model
# actually followed the weapon requirements for the chosen threat level.
# Raising here feeds back into the retry loop rather than silently returning
# a scenario that doesn't match what was asked for.
# ─────────────────────────────────────────────────────────────────────────────

def _validate_weapons(scenario: Scenario, threat_level: str) -> None:
    weapons = scenario.bad_actor.physical_weapons

    if threat_level == "high":
        # High threat specifically requires at least one weapon tagged lethal.
        lethal = [w for w in weapons if w.lethality.lower() == "lethal"]
        if not lethal:
            raise ValueError(
                f"High-threat scenario is missing a lethal weapon. "
                f"Weapons found: {[w.name for w in weapons] or 'none'}. Retrying..."
            )

    elif threat_level == "medium":
        # Medium threat just needs any weapon present — lethality is checked by the model.
        if not weapons:
            raise ValueError(
                "Medium-threat scenario generated no weapons at all. Retrying..."
            )


# ─────────────────────────────────────────────────────────────────────────────
# 6. XML Generation with Retry Logic
#
# The main generation loop. Runs the model, applies all post-processing and
# validation steps, and retries on failure. Each attempt is independent, so
# a different random seed is effectively used each time for sampled models.
#
# Raises RuntimeError if no valid scenario is produced within the retry budget.
# ─────────────────────────────────────────────────────────────────────────────

def generate_raw_xml(user_request: str, threat_level: str = "low", retries: int = 3) -> str:
    for attempt in range(retries):
        try:
            raw = _run_model(user_request, threat_level)

            # Apply post-processing in order: fences → truncation → quirk patches.
            raw = _strip_markdown_fences(raw)
            raw = _recover_truncated_xml(raw)
            raw = _patch_name_tags(raw)

            xml_text = extract_xml(raw)
            ET.fromstring(xml_text)  # Confirm the XML is well-formed before going further.

            # Validate weapon constraints before accepting the result.
            scenario = scenario_from_xml(xml_text)
            _validate_weapons(scenario, threat_level)

            print("\n================ RAW MODEL OUTPUT ================\n")
            print(raw)
            print("\n==================================================\n")
            return raw

        except (ValueError, ET.ParseError) as e:
            print(f"Attempt {attempt + 1}/{retries} failed: {e}. Retrying...")

    raise RuntimeError(f"Failed to generate valid XML after {retries} attempts.")


# ─────────────────────────────────────────────────────────────────────────────
# 7. XML File I/O
#
# Simple helpers for persisting generated scenarios to disk. Saving lets you
# cache expensive model outputs and reload them without re-running inference.
# ─────────────────────────────────────────────────────────────────────────────

def save_xml(xml_text: str, path: str) -> None:
    """Write a scenario XML string to the given file path, creating directories as needed."""
    path = os.path.abspath(path)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        f.write(xml_text)


def load_xml(path: str) -> str:
    """Read and return the raw XML string from a previously saved scenario file."""
    path = os.path.abspath(path)
    with open(path, "r", encoding="utf-8") as f:
        return f.read()


# ─────────────────────────────────────────────────────────────────────────────
# 8. XML Block Extraction
#
# Pulls just the <scenario>...</scenario> block out of the raw model output,
# which may contain stray text, warnings, or partial duplicates. We take the
# *last* occurrence of both tags to handle cases where the model restarts
# its output partway through.
# ─────────────────────────────────────────────────────────────────────────────

def extract_xml(text: str) -> str:
    starts = [i for i in range(len(text)) if text.startswith("<scenario>", i)]
    ends   = [i for i in range(len(text)) if text.startswith("</scenario>", i)]

    if not starts or not ends:
        raise ValueError("No complete <scenario>...</scenario> block found in model output.")

    # Use the last occurrence of each tag to avoid getting tripped up by
    # a model that starts over mid-generation.
    start = starts[-1]
    end   = ends[-1] + len("</scenario>")
    return text[start:end].strip()


# ─────────────────────────────────────────────────────────────────────────────
# 9. Safe XML Utility Helpers
#
# These small helpers make the parsing code above less repetitive and more
# defensive. The model occasionally omits optional elements entirely, so we
# need to handle missing nodes gracefully instead of crashing.
# ─────────────────────────────────────────────────────────────────────────────

def get_list(node, tag, subtag):
    """
    Extract a list of text values from a nested XML structure like:
        <tag><subtag>value</subtag><subtag>value</subtag></tag>
    Returns an empty list if the parent tag doesn't exist.
    """
    if node is None:
        return []
    parent = node.find(tag)
    if parent is None:
        return []
    return [child.text for child in parent.findall(subtag) if child.text]


def get_bool(node, tag, default: bool = False) -> bool:
    """
    Parse a true/false XML element into a Python bool.
    Falls back to `default` if the element is missing or has an unexpected value.
    """
    text = node.findtext(tag, default="").strip().lower()
    if text == "true":
        return True
    if text == "false":
        return False
    return default


def _require_node(root: ET.Element, tag: str) -> ET.Element:
    """
    Finds a required element in the XML tree, with a fallback deep search.
    If the element is missing entirely, raises a clear ValueError rather than
    returning None and letting things fail somewhere confusing downstream.
    """
    # Try direct child first (the expected structure).
    node = root.find(tag)
    if node is not None:
        return node
    # Some models nest elements unexpectedly — do a deep search as a fallback.
    node = root.find(f".//{tag}")
    if node is not None:
        print(f"[WARN] <{tag}> was not a direct child of <scenario>; found deeper.")
        return node
    # If still nothing, surface a helpful error with a snippet of what we got.
    xml_snippet = ET.tostring(root, encoding="unicode")[:600]
    raise ValueError(f"Required XML element <{tag}> not found.\nXML snippet: {xml_snippet}")


# ─────────────────────────────────────────────────────────────────────────────
# 10. Parsing Weapons and Sensors
#
# Separated from the main scenario parser to keep each function focused.
# Both skip entries with empty or "none" values that models sometimes emit
# as placeholders when there's nothing meaningful to put there.
# ─────────────────────────────────────────────────────────────────────────────

def parse_physical_weapons(ba_node: ET.Element) -> list[PhysicalWeapon]:
    """
    Extracts all <weapon> entries from the bad actor's <physical_weapons> block.
    Weapons with blank or "none" names are filtered out — these are usually
    placeholder tags the model emits when it means to leave the section empty.
    """
    weapons_node = ba_node.find("physical_weapons")
    if weapons_node is None:
        return []
    return [
        PhysicalWeapon(
            name=w.findtext("name", default=""),
            lethality=w.findtext("lethality", default="unknown"),
            concealed=get_bool(w, "concealed", default=False),
            description=w.findtext("description")
        )
        for w in weapons_node.findall("weapon")
        if w.findtext("name", default="").strip().lower() not in ("", "none")
    ]


def parse_sensors(ba_node: ET.Element) -> list[Sensor]:
    """Extracts all <sensor> entries from the bad actor's <sensors> block."""
    sensors_node = ba_node.find("sensors")
    if sensors_node is None:
        return []
    return [
        Sensor(
            id=s.findtext("id", default=""),
            type=s.findtext("type", default=""),
            location=s.findtext("location", default=""),
            active=get_bool(s, "active", default=True),
            description=s.findtext("description")
        )
        for s in sensors_node.findall("sensor")
    ]


# ─────────────────────────────────────────────────────────────────────────────
# 11. XML → Dataclass Conversion
#
# Turns a raw XML string into a fully typed Scenario object. This is the bridge
# between "text the model produced" and "structured data the rest of the app
# can work with". Each section delegates to the helpers above to stay readable.
# ─────────────────────────────────────────────────────────────────────────────

def scenario_from_xml(xml_text: str) -> Scenario:
    root = ET.fromstring(xml_text)

    # Parse the physical setting of the scenario.
    env_node = _require_node(root, "environment")
    env = Environment(
        name=env_node.findtext("name", default=""),
        time_of_day=env_node.findtext("time_of_day", default=""),
        weather=env_node.findtext("weather", default=""),
        key_areas=get_list(env_node, "key_areas", "area")
    )

    # Parse all non-threat entities (guards, staff, bystanders, etc.).
    entities_node = _require_node(root, "entities")
    entities = [
        Entity(
            id=e.findtext("id", default=""),
            type=e.findtext("type", default=""),
            role=e.findtext("role"),
            location=e.findtext("location", default=""),
            capabilities=get_list(e, "capabilities", "capability")
        )
        for e in entities_node.findall("entity")
    ]

    # Parse what each side is trying to achieve and how success is measured.
    objectives_node = _require_node(root, "objectives")
    objectives = [
        Objective(
            id=o.findtext("id", default=""),
            side=o.findtext("side", default=""),
            description=o.findtext("description", default=""),
            success_conditions=get_list(o, "success_conditions", "condition")
        )
        for o in objectives_node.findall("objective")
    ]

    # Parse the bad actor — the central figure of every scenario.
    # Weapons and sensors are handled by their dedicated parsers above.
    ba_node = _require_node(root, "bad_actor")
    bad_actor = BadActor(
        id=ba_node.findtext("id", default=""),
        type=ba_node.findtext("type", default=""),
        motivation=ba_node.findtext("motivation", default=""),
        entry_method=ba_node.findtext("entry_method", default=""),
        malicious_actions=get_list(ba_node, "malicious_actions", "action"),
        location=ba_node.findtext("location", default=""),
        capabilities=get_list(ba_node, "capabilities", "capability"),
        physical_weapons=parse_physical_weapons(ba_node),
        sensors=parse_sensors(ba_node)
    )

    return Scenario(
        name=root.findtext("name", default=""),
        description=root.findtext("description", default=""),
        environment=env,
        entities=entities,
        objectives=objectives,
        bad_actor=bad_actor
    )


# ─────────────────────────────────────────────────────────────────────────────
# 12. Public Entry Point
#
# This is the function you call from outside this module. It wraps the full
# pipeline: cache check → generation → save → parse → return.
#
# Caching is opt-in via xml_path. If the file already exists and
# force_regenerate is False, we skip inference entirely and load from disk.
# This is useful during development when you want to iterate on parsing
# logic without burning GPU time on repeated model calls.
# ─────────────────────────────────────────────────────────────────────────────

def generate_scenario(
    user_request: str,
    xml_path: str | None = None,
    threat_level: str = "low",
    force_regenerate: bool = False,
) -> Scenario:
    """
    Generate or load a security scenario from natural language.

    Args:
        user_request:     Natural language description of what kind of scenario to create.
        xml_path:         Optional file path to save (or load) the scenario XML.
                          If the file already exists, it's used as a cache.
        threat_level:     Controls the bad actor's armament. One of: "low", "medium", "high".
        force_regenerate: Set to True to ignore any cached XML and run the model again.

    Returns:
        A fully populated Scenario dataclass ready to use.
    """
    use_cache = xml_path and os.path.exists(xml_path) and not force_regenerate

    if use_cache:
        print(f"[INFO] Loading existing scenario from {xml_path}")
        raw = load_xml(xml_path)
    else:
        if force_regenerate and xml_path and os.path.exists(xml_path):
            print(f"[INFO] force_regenerate=True — ignoring cached {xml_path}")
        raw = generate_raw_xml(user_request, threat_level=threat_level)
        if xml_path:
            save_xml(raw, xml_path)

    xml_text = extract_xml(raw)
    return scenario_from_xml(xml_text)