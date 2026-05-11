from dataclasses import dataclass, field
from typing import List, Optional


@dataclass
class Environment:
    name: str
    time_of_day: str
    weather: str
    key_areas: List[str]


@dataclass
class Entity:
    id: str
    type: str
    role: Optional[str]
    location: str
    capabilities: List[str]


@dataclass
class Objective:
    id: str
    side: str
    description: str
    success_conditions: List[str]


@dataclass
class PhysicalWeapon:
    name: str                       # e.g. "Pistol", "Knife", "Taser"
    lethality: str                  # e.g. "lethal", "non-lethal"
    concealed: bool                 # whether it's hidden on the actor
    description: Optional[str]      # any extra detail e.g. "suppressed", "loaded"


@dataclass
class Sensor:
    id: str                         # e.g. "sensor_001"
    type: str                       # e.g. "motion_detector", "camera", "alarm"
    location: str                   # e.g. "hallway outside server room"
    active: bool                    # whether it's currently operational
    description: Optional[str]      # e.g. "infrared, 180-degree field of view"


@dataclass
class BadActor:
    id: str
    type: str                       # e.g. "intruder", "insider_threat", "saboteur"
    motivation: str                 # e.g. "data theft", "sabotage", "espionage"
    entry_method: str               # e.g. "forced entry", "stolen credentials"
    malicious_actions: List[str]    # ordered sequence of what they do
    location: str                   # where they start / operate
    capabilities: List[str]
    physical_weapons: List[PhysicalWeapon] = field(default_factory=list)
    sensors: List[Sensor] = field(default_factory=list)


@dataclass
class Scenario:
    name: str
    description: str
    environment: Environment
    entities: List[Entity]
    objectives: List[Objective]
    bad_actor: BadActor