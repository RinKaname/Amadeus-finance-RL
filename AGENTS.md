# AGENTS.md — RinKaname/Amadeus-finance-RL

> Migrated from Google Jules memories for Google Antigravity.

## Workflow & Preferences

- Before making code changes, enter deep planning mode: ask clarifying questions to confirm assumptions and requirements (avoiding questions whose answers can be derived directly from the codebase). Create an execution plan only after requirements are clear; once approved, execute autonomously without asking for further confirmation unless blocked.

## Build, Run & Test

- Core Python dependencies for the project include gymnasium, numpy, tqdm, torch, tensordict, and torchrl.

## Architecture & Project Notes

- The project utilizes a DreamerV3-based Reinforcement Learning architecture implemented via torchrl.
- The user views the assistant as a collaborative co-author and appreciates plain-English explanations of complex mathematical or AI-generated concepts.
- The user prefers replacing standard 'magic numbers' in code with descriptive, class-level constants.
- The user intentionally pads neural network observation spaces to powers of 2 (e.g., 64) for optimal GPU tensor alignment; these should be preserved and not treated as arbitrary 'magic numbers'.
- The repository is 'Amadeus-finance-RL', a custom Gymnasium environment for Reinforcement Learning focused on financial trading (stocks and options).
