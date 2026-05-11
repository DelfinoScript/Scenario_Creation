Security Scenario Generator 

This project creates structured security scenarios using a large language model. A user provides a natural‑language request, and the system generates a complete scenario in XML, then converts it into Python dataclasses for programmatic use. The workflow ensures consistent structure, predictable fields, and machine‑readable output suitable for simulation, training, or analysis.

The system performs four core tasks:
- Builds a strict XML prompt describing the required scenario structure
- Sends the prompt to a language model to generate the scenario
- Extracts the <scenario>...</scenario> block from the model’s output
- Parses the XML into typed Python objects (Scenario, Environment, Entity, Objective)
The final result is a fully populated Scenario object that can be printed, serialized, or used in downstream systems.

This project is designed so you can swap in any other causal language model that works with AutoTokenizer and AutoModelForCausalLM. The core logic doesn’t depend on Phi‑3 specifically; it only requires a model that can:
- Accept a text prompt
- Generate text with .generate()
- Follow formatting instructions well enough to produce valid XML
The only part you change is the model being used.

The current system does the following
• 	Takes a natural-language request
• 	Generates a new scenario each time
• 	Parses it into structured dataclasses
• 	Prints it

pip install requirments.txt