# Build from scratch, on mature libraries

We had three earlier codebases to lift from (Aftershock, arms-lab, the old replica). We write rplat from scratch and carry their lessons over as requirements and tests under `tests/lessons/`, because their code baked in assumptions we now reject (fixed fps, one arm model, cloud-required control). Mature open source and managed services, LeRobot first among them, are used as optional add-ons behind adapters, so "from scratch" never means rewriting a healthy upstream.
