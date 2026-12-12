"""Independent, fixed-template searches starting from configured alpha factors."""

from __future__ import annotations

from collections import Counter
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import asdict
from hashlib import sha256
from math import isfinite
from random import Random

from vnpy.alpha.alpha_formula import Alpha
from vnpy.alpha.expression.expression_node import Node, OperatorNode
from vnpy.alpha.mining.mining_config import SearchSpace
from vnpy.alpha.mining.mining_generator import ExpressionGenerator
from vnpy.alpha.mining.mining_schema import Candidate, tree_fingerprint

from .ga_config import EvolutionConfig
from .ga_crossover import RestrictedCrossover
from .ga_fitness import FitnessEvaluator
from .ga_mutator import PointMutator
from .ga_population import Fitness, Individual, Population
from .ga_selector import Selector
from .ga_structure import structure_signature
from .ga_tree import _nodes, _replace


def _finite_diagnostics(value):
    """Keep invalid fitness reports writable as strict JSON (NaN becomes null)."""
    if isinstance(value, float) and not isfinite(value):
        return None
    if isinstance(value, dict):
        return {key: _finite_diagnostics(child) for key, child in value.items()}
    if isinstance(value, (list, tuple)):
        return [_finite_diagnostics(child) for child in value]
    return value


class WarmStartEvolutionEngine:
    """Start with one seed per run; preserve its ordered tree and argument roles.

    The first expansion samples point mutations without replacement. Later
    generations select mutation, same-path crossover or reproduction.
    Deduplication is local to each generation. Training fitness is cached only
    within one run() call, bound to the evaluator's data and scoring setup.
    """

    def __init__(
        self, space: SearchSpace, config: EvolutionConfig, evaluator: FitnessEvaluator,
        *, seed_alphas: Sequence[Mapping[str, str]] = (),
    ) -> None:
        self.space, self.config, self.evaluator = space, config, evaluator
        self.seed_alphas = tuple(seed_alphas)
        self.validator = ExpressionGenerator(space, config.seed)
        self.seed_admission: list[dict] = []
        self.seed_runs: list[dict] = []
        self.populations: list[Population] = []
        self._fitness_cache: dict[str, Fitness] = {}
        self._evaluations = self._cache_hits = self._event_index = 0

    def _evaluate(self, tree: Node) -> Fitness:
        key = tree_fingerprint(tree)
        if key not in self._fitness_cache:
            # Unexpected scorer exceptions propagate; only explicit invalid
            # Fitness outcomes are treated as rejected candidates.
            self._fitness_cache[key] = self.evaluator.score(tree)
            self._evaluations += 1
        else:
            self._cache_hits += 1
        return self._fitness_cache[key]

    def _fitness_error(self, fitness: Fitness) -> str | None:
        if fitness.outcome != "scored" or fitness.error:
            return f"training fitness {fitness.outcome}: {fitness.error or fitness.ic_days}"
        numbers = (fitness.score, fitness.coverage, fitness.rank_ic)
        if any(value is None or not isfinite(value) for value in numbers):
            return "nonfinite training fitness"
        if fitness.ic_days < self.config.min_days or not 0 < fitness.coverage <= 1:
            return "insufficient training coverage or valid IC days (possibly a constant factor)"
        if any(value is not None and not isfinite(value)
               for value in (fitness.ic_std, fitness.stability)):
            return "nonfinite training diagnostics"
        return None

    def _individual(
        self, tree: Node, analysis, generation: int, origin: str,
        parents: tuple[str, ...], seed_name: str,
    ) -> tuple[Individual | None, str | None]:
        fitness = self._evaluate(tree)
        reason = self._fitness_error(fitness)
        if reason:
            return None, reason
        return Individual(
            Candidate(tree, generation, analysis.lookback, tuple(sorted(analysis.fields))),
            fitness, origin, parents, seed_name,
        ), None

    def _admit_seed(self, index: int, raw) -> Individual | None:
        record = {"index": index, "name": None, "formula": None, "status": "rejected"}
        self.seed_admission.append(record)
        try:
            if not isinstance(raw, Mapping):
                raise ValueError("seed alpha must be a name/formula object")
            record.update(name=raw.get("name"), formula=raw.get("formula"))
            alpha = Alpha(raw.get("name"), raw.get("formula"))
            tree = alpha.parse()
            analysis = self.validator.validate_tree(tree)
            template = structure_signature(tree)
        except (ValueError, TypeError, KeyError) as exc:
            record["reason"] = f"invalid formula: {exc}"
            return None
        item, reason = self._individual(tree, analysis, 0, "seed", (), alpha.name)
        record.update(fingerprint=tree_fingerprint(tree), template=template,
                      training=_finite_diagnostics(asdict(self._fitness_cache[tree_fingerprint(tree)])))
        if item is None:
            record["reason"] = reason
            return None
        record.update(status="admitted", training_score=item.fitness.score)
        return item

    def _propose(
        self, population: Population, random: Random,
        selector: Selector, mutator: PointMutator, crossover: RestrictedCrossover,
        first_mutations: Iterator[Node] | None,
    ) -> tuple[Node | None, str, tuple[str, ...]]:
        if first_mutations is not None:
            return (next(first_mutations, None), "point_mutation",
                    (population.members[0].candidate.fingerprint,))
        left = selector.select(population)
        parents = (left.candidate.fingerprint,)
        draw = random.random()
        if draw < self.config.point_mutation_probability:
            return mutator.mutate(left.candidate.tree), "point_mutation", parents
        if draw < self.config.point_mutation_probability + self.config.crossover_probability:
            if len(population.members) < 2:
                return None, "crossover", parents
            right = selector.select(population, exclude=left)
            return (crossover.cross(left.candidate.tree, right.candidate.tree), "crossover",
                    parents + (right.candidate.fingerprint,))
        return left.candidate.tree, "reproduction", parents

    def _prune_seed(self, seed: Individual) -> tuple[Individual, dict]:
        """在开始演化前，用训练集评分尝试简化一个种子公式。

        参数:
            seed: 已通过合法性检查和训练集评价的种子个体。
                seed.candidate.tree 是待剪枝的表达式树，
                seed.fitness 是比较剪枝效果时使用的原始训练集成绩。

        返回:
            (选中的个体, 剪枝记录)。若没有候选通过检查，个体仍为原始 seed
            记录包含已评分候选数、是否选中剪枝结果、原公式和结果公式。

        每个候选都从原始种子出发，只做一次节点替换；不会对已经剪过的
        候选继续剪枝。这里不使用留出集，也不修改原种子。
        """
        # 默认保留原始种子；只有找到合格的简化公式才替换它。
        best = seed
        # 只统计通过结构验证、实际进入评分流程的候选。
        evaluated = 0
        # 避免同一个简化公式在本次剪枝中重复尝试。
        seen = {seed.candidate.fingerprint}
        original = seed.fitness
        # path 表示节点在原始树中的位置；每个候选都从原树构造。
        for path, node in _nodes(seed.candidate.tree):
            # 只有运算节点有可用于替换自身的子节点。
            if not isinstance(node, OperatorNode):
                continue
            for child in node.children:
                # 控制每个种子的评分预算；设为 0 时关闭剪枝
                if evaluated >= self.config.pruning_max_evaluations:
                    break
                # 例如把 Mean(close, 5) 替换为 close；原表达式树不变。
                tree = _replace(seed.candidate.tree, path, child)
                key = tree_fingerprint(tree)
                if key in seen:
                    continue
                seen.add(key)
                try:
                    # 剪掉节点后仍须满足搜索空间的字段、算子和结构限制。
                    analysis = self.validator.validate_tree(tree)
                except (ValueError, TypeError, KeyError):
                    continue
                evaluated += 1
                # 只使用训练集评价；记录来源及原种子指纹，便于追踪。
                item, reason = self._individual(tree, analysis, 0, "pruning",
                                                (seed.candidate.fingerprint,), seed.seed_name)
                if reason or item is None:
                    continue
                f = item.fitness
                # 与原种子比较：IC 必须同号，绝对值的下降不能超过配置值；
                # 覆盖率和有效 IC 天数至少保留 95%，综合评分不能下降。
                # 任一条件不满足就放弃该候选，继续尝试其他位置。
                if (original.rank_ic is None or f.rank_ic is None
                        or original.rank_ic * f.rank_ic <= 0
                        or abs(f.rank_ic) < abs(original.rank_ic) - self.config.pruning_max_ic_loss
                        or f.coverage < original.coverage * 0.95
                        or f.ic_days < original.ic_days * 0.95
                        or f.score < original.score):
                    continue
                # 在合格候选中选综合评分最高者；分数相同时保留先遇到的。
                if (best is seed or f.score > best.fitness.score):
                    best = item
            if evaluated >= self.config.pruning_max_evaluations:
                break
        # 将选中结果和可追踪的摘要交给调用方。
        return best, {"evaluated": evaluated, "selected": best is not seed,
                      "original": seed.candidate.formula, "result": best.candidate.formula}

    def _emit(self, created: list[Individual], summary: dict, on_generation) -> None:
        # A global event id avoids overwriting files across independent seeds.
        # summary['generation'] retains the seed-local generation (0 is seed).
        self._event_index += 1
        summary["event_index"] = self._event_index
        if on_generation is not None:
            on_generation(self._event_index, created, summary)

    def _evolve_seed(self, index: int, seed: Individual, on_generation) -> list[Individual]:
        template = structure_signature(seed.candidate.tree)
        payload = f"{self.config.seed}:{index}:{seed.candidate.fingerprint}".encode()
        random_seed = int.from_bytes(sha256(payload).digest()[:8], "big")
        random = Random(random_seed)
        selector = Selector(random, self.config.tournament_size)
        mutator = PointMutator(self.space, random)
        crossover = RestrictedCrossover(random)
        initial_random_state = random.getstate()
        population = Population(0, (seed,))
        discovered = {seed.candidate.fingerprint: seed}
        summaries = []
        evaluations_before, hits_before = self._evaluations, self._cache_hits
        context = {"strategy": "warm_start", "seed_index": index,
                   "seed_name": seed.seed_name, "seed_formula": seed.candidate.formula,
                   "template": template, "random_seed": random_seed}
        initial = {**context, "generation": 0, "population_size": 1,
                   "new_candidates": 1, "origins": {seed.origin: 1},
                   "best_training_score": seed.fitness.score}
        self._emit([seed], initial, on_generation)

        stop_reason = "completed_generations"
        for generation in range(1, self.config.generations + 1):
            first_mutations = mutator.iter_mutations(seed.candidate.tree) if generation == 1 else None
            elites = population.elites(self.config.elite_size)
            accepted = list(elites)
            next_seen = {item.candidate.fingerprint for item in elites}
            created: list[Individual] = []
            attempts = duplicates = invalid = 0
            reasons: Counter[str] = Counter()
            origins: Counter[str] = Counter()
            operations: Counter[str] = Counter()
            evaluations_before_generation = self._evaluations
            hits_before_generation = self._cache_hits
            while (len(accepted) < self.config.population_size
                   and attempts < self.config.attempts_per_generation):
                tree, origin, parents = self._propose(
                    population, random, selector, mutator, crossover, first_mutations,
                )
                if tree is None and first_mutations is not None:
                    stop_reason = "mutation_space_exhausted"
                    break
                attempts += 1
                operations[origin] += 1
                if tree is None:
                    invalid += 1
                    reasons[f"{origin}: no changed compatible offspring"] += 1
                    continue
                try:
                    key = tree_fingerprint(tree)
                    if key in next_seen:
                        duplicates += 1
                        continue
                    if structure_signature(tree) != template:
                        raise ValueError("offspring violates the seed template")
                    analysis = self.validator.validate_tree(tree)
                except (ValueError, TypeError, KeyError) as exc:
                    invalid += 1
                    reasons[f"invalid expression: {exc}"] += 1
                    continue
                item, reason = self._individual(
                    tree, analysis, generation, origin, parents, seed.seed_name,
                )
                if item is None:
                    invalid += 1
                    reasons[reason] += 1
                    continue
                accepted.append(item)
                next_seen.add(key)
                created.append(item)
                discovered.setdefault(key, item)
                origins[origin] += 1
            population = Population(generation, tuple(accepted))
            if len(accepted) < self.config.population_size and stop_reason == "completed_generations":
                stop_reason = "attempt_limit_reached"
            summary = {
                **context, "generation": generation,
                "population_size": len(accepted), "target_size": self.config.population_size,
                "elites": len(elites), "valid": len(created), "new_candidates": len(created),
                "attempts": attempts, "duplicates": duplicates, "invalid": invalid,
                "rejections": dict(reasons), "operations": dict(operations), "origins": dict(origins),
                "evaluations": self._evaluations - evaluations_before_generation,
                "cache_hits": self._cache_hits - hits_before_generation,
                "best_training_score": population.ranked()[0].fitness.score,
                "random_state": random.getstate(),
                "stop_reason": stop_reason if stop_reason != "completed_generations"
                or generation == self.config.generations else None,
            }
            summaries.append(summary)
            self._emit(created, summary, on_generation)
            if stop_reason != "completed_generations":
                break
        self.populations.append(population)
        self.seed_runs.append({
            **context, "initial_random_state": initial_random_state,
            "final_random_state": random.getstate(), "generations": population.generation,
            "population_size": len(population.members), "unique_candidates": len(discovered),
            "evaluations": self._evaluations - evaluations_before,
            "cache_hits": self._cache_hits - hits_before,
            "stop_reason": stop_reason, "best": population.ranked()[0].record(),
            "history": summaries,
        })
        return list(discovered.values())

    def run(self, on_generation=None) -> list[Individual]:
        """Return unique evaluated candidates, including every admitted seed.

        Re-running creates a fresh cache and RNGs, so no expression-only cache
        can leak fitness across datasets, label configurations or experiments.
        """
        self.seed_admission.clear()
        self.seed_runs.clear()
        self.populations.clear()
        self._fitness_cache.clear()
        self._evaluations = self._cache_hits = self._event_index = 0
        if not self.seed_alphas:
            raise ValueError("warm_start requires at least one configured alpha seed")
        discovered: dict[str, Individual] = {}
        for index, raw in enumerate(self.seed_alphas):
            evaluations_before_seed, hits_before_seed = self._evaluations, self._cache_hits
            seed = self._admit_seed(index, raw)
            if seed is not None:
                original_seed = seed
                seed, pruning = self._prune_seed(seed)
                self.seed_admission[-1]["pruning"] = pruning
                seed_evaluations = self._evaluations - evaluations_before_seed
                seed_hits = self._cache_hits - hits_before_seed
                if seed is not original_seed:
                    discovered.setdefault(original_seed.candidate.fingerprint, original_seed)
                    self._emit([original_seed], {"strategy": "warm_start", "seed_index": index,
                               "seed_name": original_seed.seed_name, "generation": 0,
                               "new_candidates": 1, "origins": {"seed": 1},
                               "best_training_score": original_seed.fitness.score}, on_generation)
                for item in self._evolve_seed(index, seed, on_generation):
                    discovered.setdefault(item.candidate.fingerprint, item)
                self.seed_runs[-1]["pruning"] = pruning
                self.seed_runs[-1]["evaluations"] += seed_evaluations
                self.seed_runs[-1]["cache_hits"] += seed_hits
        if not self.seed_runs:
            reasons = "; ".join(str(row.get("reason")) for row in self.seed_admission)
            raise ValueError(f"warm_start has no valid training seeds: {reasons}")
        return list(discovered.values())
