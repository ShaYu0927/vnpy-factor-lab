"""Parent selection from the current population."""

from __future__ import annotations

from random import Random

from .ga_population import Individual, Population


class Selector:
    """Select a parent with a bounded tournament from the current population."""

    def __init__(self, random: Random, tournament_size: int) -> None:
        if tournament_size < 1:
            raise ValueError("tournament_size must be positive")
        self.random = random
        self.tournament_size = tournament_size
        self.review_priorities: dict[str, int] = {}

    def select(self, population: Population, *, exclude: Individual | None = None) -> Individual:
        members = population.members
        if exclude is not None:
            members = tuple(item for item in members if item is not exclude)
        if not members:
            raise ValueError("cannot select a parent from an empty population")
        contestants = self.random.sample(members, min(self.tournament_size, len(members)))
        best = max(contestants, key=lambda item: item.fitness.score)
        if not self.review_priorities:
            return best
        minimum_score = best.fitness.score - abs(best.fitness.score) * 0.05
        return max(
            (item for item in contestants if item.fitness.score >= minimum_score),
            key=lambda item: (
                self.review_priorities.get(item.candidate.fingerprint, 0),
                item.fitness.score,
            ),
        )
