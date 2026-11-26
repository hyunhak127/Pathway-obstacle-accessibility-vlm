# Project guidance

This repository contains a Korean notebook project that explains pedestrian accessibility issues from AI Hub sidewalk photographs. Keep explanations and user documentation in Korean.

## Development

- Use Python 3.14 for local development and CI.
- Keep notebooks, CSV templates and documentation in the repository root.
- Install local dependencies with `python -m pip install -r requirements-dev.txt`.
- Before submitting a change, run `python scripts/check_project.py`.
- Store AI Hub archives, source images and model weights locally. Document their source and acquisition steps instead of committing them.
- Do not merge a PR while its CI is failing or pending. Fix failures and verify the latest head commit's checks before merging.

## Code Review Rules

- Flag answers or labels that assert measured passage width, legal compliance, safety, or wheelchair passage from an uncalibrated photograph without evidence. Separate visible observations, possible impacts and limitations.
- Flag experiment comparisons that reuse the same or near-duplicate scenes across training and evaluation. Split by scene/source sequence before comparing models, and record the evaluation conditions.
- Flag code or notebook output that publishes AI Hub images, credentials or local private paths. Preserve local-only data handling and document dataset access requirements.
