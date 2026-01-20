# dissonance

A quantitative harmonic analysis tool for measuring consonance,
resolution, and accumulated tension over time from audio waveforms.

## What it computes
- Frame-level consonance (interval-content based)
- Resolution events (consonance increase via smooth voice leading)
- Integrated tension debt
- Direction-change (sign flip) count
- Least-squares consonance trend

## Quick start

```bash
python -m dmeter.analyze_and_store input.wav --db dissonance.db

