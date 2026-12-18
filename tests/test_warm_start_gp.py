"""Check warm-start GP invariants, finite failure and training isolation."""

from dataclasses import replace
import json
from random import Random

import pytest

from vnpy.alpha.alpha_formula import Alpha
from vnpy.alpha.expression.expression_node import ConstantNode, FieldNode, WindowNode
from vnpy.alpha.mining.ga.ga_config import EvolutionConfig
from vnpy.alpha.mining.ga.ga_crossover import RestrictedCrossover
from vnpy.alpha.mining.ga.ga_mutator import PointMutator
from vnpy.alpha.mining.ga.ga_population import Fitness
from vnpy.alpha.mining.ga.ga_structure import structure_signature
from vnpy.alpha.mining.ga.ga_tree import _nodes, _replace
from vnpy.alpha.mining.ga.ga_warm_start import WarmStartEvolutionEngine
from vnpy.alpha.mining.mining_config import SearchSpace
from vnpy.alpha.mining.mining_generator import ExpressionGenerator
from vnpy.alpha.mining.mining_schema import tree_fingerprint


def parse(formula):
    """
    @brief 将测试公式解析为表达式树。

    @param formula (str)
    """
    return Alpha("seed", formula).parse()


class TrainingScorer:
    """Deterministic scoring double; reject any accidental holdout request."""

    def __init__(self):
        """
        @brief 初始化替身评分器的候选得分及调用记录。
        """
        self.calls = []
        self.offset = 0

    def score(self, tree, *, holdout=False):
        """
        @brief 为测试候选返回训练适应度。

        @param tree (Node)
        @param holdout (bool)
        """
        assert not holdout
        self.calls.append(tree_fingerprint(tree))
        value = int(tree_fingerprint(tree)[:8], 16) / 2**32 + self.offset
        return Fitness(value, 0.1, 10, 1, direction=1)


def options(**kwargs):
    """
    @brief 构造用于热启动遗传搜索的测试配置。

    @param kwargs (Any) 可变关键字参数。
    """
    return EvolutionConfig(**{
        "strategy": "warm_start", "population_size": 4, "elite_size": 1,
        "generations": 3, "attempts_per_generation": 100, "min_days": 2, "tournament_size": 2,
        **kwargs,
    })


def test_signature_preserves_order_and_roles_instead_of_depth_or_size():
    """
    @brief 验证结构签名区分节点顺序及角色。
    """
    trees = [parse(formula) for formula in (
        "Mean(volume, 1)", "Std(volume, 3)", "Mean(high, 5)",
    )]
    assert len({structure_signature(tree) for tree in trees}) == 1
    assert len({tree_fingerprint(tree) for tree in trees}) == 3
    assert structure_signature(trees[0]) != structure_signature(parse("Abs(Mean(volume, 1))"))
    left = parse("Mean(close, 1) + volume")
    right = parse("close + Mean(volume, 1)")
    assert left.depth == right.depth
    assert len(list(left.walk())) == len(list(right.walk()))
    assert structure_signature(left) != structure_signature(right)
    assert structure_signature(parse("close + 1")) != structure_signature(parse("close + volume"))
    # Identical arity alone cannot authorize a different argument contract.
    assert structure_signature(parse("close + volume")) != structure_signature(parse("Pow(close, volume)"))


@pytest.mark.parametrize(("tree", "alternatives"), [
    (FieldNode("close"), {FieldNode("volume")}),
    (WindowNode(1), {WindowNode(3)}),
    (ConstantNode(0), {ConstantNode(1)}),
])
def test_leaf_point_mutation_changes_only_its_configured_value(tree, alternatives):
    """
    @brief 验证叶节点点变异只改动被选中的值。

    @param tree (Node)
    @param alternatives (set[Node])
    """
    space = SearchSpace(fields=("close", "volume"), windows=(1, 3), constants=(0, 1))
    assert PointMutator(space, Random(5)).mutate(tree) in alternatives


def test_point_mutation_always_preserves_parent_template_and_compiles():
    """
    @brief 验证点变异保持亲本模板且产生可编译公式。
    """
    space = SearchSpace(fields=("close", "open", "volume"), windows=(1, 3),
                        operators=("add", "sub", "div", "pow", "Mean", "Std"))
    tree = parse("close / Mean(volume, 3) - 1")
    parent = tree_fingerprint(tree)
    template = structure_signature(tree)
    mutator = PointMutator(space, Random(22))
    validator = ExpressionGenerator(space)
    changes = set()
    for _ in range(100):
        child = mutator.mutate(tree)
        assert child is not None and child != tree
        assert structure_signature(child) == template
        validator.validate_tree(child)
        changes.add(child.to_formula())
    assert len(changes) > 8
    assert tree_fingerprint(tree) == parent
    assert PointMutator(SearchSpace(fields=("close",)), Random(0)).mutate(FieldNode("close")) is None


def test_restricted_crossover_uses_same_path_and_never_changes_parents():
    """
    @brief 验证受限交叉使用同路径节点且不会改动亲本。
    """
    left = parse("Mean(close, 1) + volume")
    right = parse("Std(open, 3) * close")
    old = (tree_fingerprint(left), tree_fingerprint(right))
    right_sites = dict(_nodes(right))
    legal_children = {
        _replace(left, path, right_sites[path]) for path, _ in _nodes(left) if path
    } - {left, right}
    crossover = RestrictedCrossover(Random(32))
    for _ in range(30):
        child = crossover.cross(left, right)
        assert child in legal_children
        assert structure_signature(child) == structure_signature(left)
        ExpressionGenerator(SearchSpace(windows=(1, 3))).validate_tree(child)
    assert (tree_fingerprint(left), tree_fingerprint(right)) == old
    assert crossover.cross(left, left) is None
    assert crossover.cross(left, parse("close + Mean(volume, 1)")) is None
    assert crossover.cross(FieldNode("close"), FieldNode("volume")) is None


def test_restricted_crossover_skips_edits_that_only_copy_the_other_parent():
    """
    @brief 验证受限交叉跳过仅复制另一个亲本的编辑。
    """
    left = parse("Mean(close, 1) + volume")
    right = parse("Mean(open, 3) + volume")
    legal_children = {parse("Mean(open, 1) + volume"), parse("Mean(close, 3) + volume")}
    crossover = RestrictedCrossover(Random(32))
    assert all(crossover.cross(left, right) in legal_children for _ in range(30))
    assert crossover.cross(left, parse("Mean(open, 1) + volume")) is None


def test_each_seed_runs_independently_and_first_expansion_only_uses_points(monkeypatch):
    """
    @brief 验证各个种子独立运行，首次扩展仅执行点变异。

    @param monkeypatch (pytest.MonkeyPatch) 用于替换依赖并在测试结束后恢复的 pytest fixture。
    """
    def forbidden(*args, **kwargs):
        """
        @brief 在固定结构搜索调用被禁止的操作时让测试失败。

        @param args (Any) 可变位置参数。
        @param kwargs (Any) 可变关键字参数。
        """
        pytest.fail("warm-start must never grow arbitrary trees or subtrees")

    monkeypatch.setattr(ExpressionGenerator, "grow_tree", forbidden)
    monkeypatch.setattr(ExpressionGenerator, "grow_subtree", forbidden)
    space = SearchSpace(fields=("close", "open", "volume", "high"), windows=(1, 3))
    seeds = [{"name": "mean", "formula": "Mean(close, 1)"},
             {"name": "sum", "formula": "close + volume"}]
    scorer = TrainingScorer()
    engine = WarmStartEvolutionEngine(space, options(), scorer, seed_alphas=seeds)
    events = []
    history = engine.run(lambda event, created, summary: events.append((event, created, summary)))
    assert len(engine.seed_runs) == 2
    assert all(row["status"] == "admitted" for row in engine.seed_admission)
    assert len(history) == len({item.candidate.fingerprint for item in history})
    assert len(scorer.calls) == len(set(scorer.calls)) == len(history)
    assert sum(row["evaluations"] for row in engine.seed_runs) == len(scorer.calls)
    assert [event for event, _, _ in events] == list(range(1, len(events) + 1))
    assert engine.seed_runs[0]["random_seed"] != engine.seed_runs[1]["random_seed"]
    for seed_index, run in enumerate(engine.seed_runs):
        assert run["stop_reason"] == "completed_generations"
        scores = [summary["best_training_score"] for summary in run["history"]]
        assert scores == sorted(scores)
        template = structure_signature(parse(seeds[seed_index]["formula"]))
        for _, created, summary in events:
            if summary["seed_index"] != seed_index:
                continue
            if summary["generation"] == 1:
                assert summary["operations"] == {"point_mutation": summary["attempts"]}
                assert {item.origin for item in created} == {"point_mutation"}
            assert all(structure_signature(item.candidate.tree) == template for item in created)
        assert all(structure_signature(item.candidate.tree) == template
                   for item in engine.populations[seed_index].members)
    repeated = WarmStartEvolutionEngine(space, options(), TrainingScorer(), seed_alphas=seeds)
    assert repeated.run() == history
    assert repeated.seed_runs == engine.seed_runs


def test_small_space_stops_with_best_available_population():
    """
    @brief 验证搜索空间小时有限退出并保留当时最优的种群。
    """
    engine = WarmStartEvolutionEngine(
        SearchSpace(fields=("close", "volume")),
        options(population_size=4, generations=5, attempts_per_generation=7),
        TrainingScorer(), seed_alphas=[{"name": "price", "formula": "close"}],
    )
    history = engine.run()
    run = engine.seed_runs[0]
    assert len(history) == 2
    assert run["stop_reason"] == "mutation_space_exhausted"
    assert run["generations"] == 1 and run["population_size"] == 2
    assert run["history"][0]["attempts"] == 1
    assert run["history"][0]["duplicates"] == 0
    assert run["best"]["score"] == max(item.fitness.score for item in history)


def test_first_generation_still_respects_attempt_budget():
    """
    @brief 验证第一代搜索也遵守尝试预算。
    """
    engine = WarmStartEvolutionEngine(
        SearchSpace(fields=("close", "open", "volume")),
        options(attempts_per_generation=1), TrainingScorer(),
        seed_alphas=[{"name": "price", "formula": "close"}],
    )
    assert len(engine.run()) == 2
    run = engine.seed_runs[0]
    assert run["stop_reason"] == "attempt_limit_reached"
    assert run["history"][0]["attempts"] == 1


@pytest.mark.parametrize(("crossover_probability", "operation"), [
    (0, "reproduction"), (1, "crossover"),
])
def test_later_generations_follow_operation_probabilities(crossover_probability, operation, monkeypatch):
    """
    @brief 验证后续代按配置的概率选择遗传操作。

    @param crossover_probability (float)
    @param operation (str)
    @param monkeypatch (pytest.MonkeyPatch) 用于替换依赖并在测试结束后恢复的 pytest fixture。
    """
    engine = WarmStartEvolutionEngine(
        SearchSpace(fields=("close", "open", "volume", "high"), windows=(1, 3)),
        options(generations=2, point_mutation_probability=0,
                crossover_probability=crossover_probability),
        TrainingScorer(), seed_alphas=[{"name": "seed", "formula": "Mean(close, 1)"}],
    )
    cross = RestrictedCrossover.cross

    def cross_distinct_parents(self, left, right):
        """
        @brief 记录交叉操作收到的不同亲本。

        @param left (Node)
        @param right (Node)
        """
        assert left != right
        return cross(self, left, right)

    monkeypatch.setattr(RestrictedCrossover, "cross", cross_distinct_parents)
    engine.run()
    first, second = engine.seed_runs[0]["history"]
    assert first["operations"] == {"point_mutation": first["attempts"]}
    assert second["operations"] == {operation: second["attempts"]}
    assert second["best_training_score"] >= first["best_training_score"]


def test_historical_individual_can_reenter_with_cache_and_cache_resets_between_runs(monkeypatch):
    """
    @brief 验证历史个体可通过缓存重新进入种群，且运行间会重置缓存。

    @param monkeypatch (pytest.MonkeyPatch) 用于替换依赖并在测试结束后恢复的 pytest fixture。
    """
    scorer = TrainingScorer()
    engine = WarmStartEvolutionEngine(
        SearchSpace(fields=("close", "open", "volume")), options(population_size=2),
        scorer, seed_alphas=[{"name": "seed", "formula": "close"}],
    )
    # Force close to remain the elite, while open disappears and re-enters.
    original_score = scorer.score

    def score(tree):
        """
        @brief 记录候选并返回此测试中控制的适应度。

        @param tree (Node)
        """
        result = original_score(tree)
        return replace(result, score={"close": 3, "open": 2, "volume": 1}[tree.name] + scorer.offset)

    monkeypatch.setattr(scorer, "score", score)

    def run_script():
        """
        @brief 运行一次受控的热启动进化过程。
        """
        children = iter(("open", "volume", "open"))
        monkeypatch.setattr(engine, "_propose", lambda *args: (
            FieldNode(next(children)), "point_mutation", (tree_fingerprint(FieldNode("close")),),
        ))
        return engine.run()

    first = run_script()
    assert len(first) == 3 and len(scorer.calls) == 3
    assert {item.candidate.tree.name for item in engine.populations[0].members} == {"close", "open"}
    assert engine.seed_runs[0]["history"][-1]["cache_hits"] == 1
    assert engine.seed_runs[0]["stop_reason"] == "completed_generations"
    scorer.offset = 10
    second = run_script()
    assert len(scorer.calls) == 6
    assert second[0].fitness.score == first[0].fitness.score + 10


@pytest.mark.parametrize("replacement", [
    {"score": float("nan")}, {"score": float("inf")}, {"coverage": 0},
    {"rank_ic": float("nan")}, {"ic_days": 0}, {"stability": float("inf")},
    {"outcome": "insufficient_samples"}, {"error": "invalid samples"},
])
def test_invalid_seed_fitness_is_reported_without_random_fallback(replacement):
    """
    @brief 验证无效的种子评分会被报告且不会随机替代种子。

    @param replacement (dict)
    """
    scorer = TrainingScorer()
    scorer.score = lambda tree: replace(Fitness(0.5, 0.1, 10, 1), **replacement)
    engine = WarmStartEvolutionEngine(SearchSpace(), options(), scorer,
                                     seed_alphas=[{"name": "price", "formula": "close"}])
    with pytest.raises(ValueError, match="no valid training seeds"):
        engine.run()
    assert engine.seed_admission[0]["status"] == "rejected"
    assert engine.seed_admission[0]["reason"]
    assert not engine.seed_runs
    json.dumps(engine.seed_admission, allow_nan=False)


def test_invalid_first_generation_offspring_is_tried_once_and_cannot_replace_valid_elite(monkeypatch):
    """
    @brief 验证首代无效后代仅尝试一次且不会替代有效精英。

    @param monkeypatch (pytest.MonkeyPatch) 用于替换依赖并在测试结束后恢复的 pytest fixture。
    """
    scorer = TrainingScorer()
    original = scorer.score

    def score(tree):
        """
        @brief 在遍历候选时记录评分调用。

        @param tree (Node)
        """
        fitness = original(tree)
        return replace(fitness, score=float("nan")) if tree.name == "volume" else fitness

    monkeypatch.setattr(scorer, "score", score)
    engine = WarmStartEvolutionEngine(SearchSpace(fields=("close", "volume")),
                                     options(population_size=2, attempts_per_generation=5), scorer,
                                     seed_alphas=[{"name": "price", "formula": "close"}])
    history = engine.run()
    assert len(history) == 1
    assert len(scorer.calls) == 2
    assert engine.seed_runs[0]["history"][0]["invalid"] == 1
    assert engine.seed_runs[0]["history"][0]["cache_hits"] == 0
    assert engine.seed_runs[0]["stop_reason"] == "mutation_space_exhausted"


def test_empty_invalid_and_out_of_budget_seeds_have_explicit_reasons():
    """
    @brief 验证空、无效及超预算种子都有明确的拒绝原因。
    """
    engine = WarmStartEvolutionEngine(SearchSpace(), options(), TrainingScorer())
    with pytest.raises(ValueError, match="at least one"):
        engine.run()
    engine = WarmStartEvolutionEngine(
        SearchSpace(max_depth=2), options(), TrainingScorer(), seed_alphas=[
            {"name": "unknown", "formula": "future_return"},
            {"name": "deep", "formula": "Mean(Mean(close, 5), 5)"},
            {"name": "constant", "formula": "1"},
        ],
    )
    with pytest.raises(ValueError, match="no valid training seeds"):
        engine.run()
    assert "future" in engine.seed_admission[0]["reason"]
    assert "max_depth" in engine.seed_admission[1]["reason"]
    assert "field" in engine.seed_admission[2]["reason"]


def test_unexpected_scorer_error_propagates(monkeypatch):
    """
    @brief 验证意外的评分异常向调用方传播。

    @param monkeypatch (pytest.MonkeyPatch) 用于替换依赖并在测试结束后恢复的 pytest fixture。
    """
    def fail(tree):
        """
        @brief 模拟测试中的搜索失败。

        @param tree (Node)
        """
        raise RuntimeError("scorer bug")

    scorer = TrainingScorer()
    monkeypatch.setattr(scorer, "score", fail)
    engine = WarmStartEvolutionEngine(SearchSpace(), options(), scorer,
                                     seed_alphas=[{"name": "price", "formula": "close"}])
    with pytest.raises(RuntimeError, match="scorer bug"):
        engine.run()


@pytest.mark.parametrize("kwargs", [
    {"strategy": "unknown"}, {"point_mutation_probability": -0.1},
    {"crossover_probability": float("nan")}, {"crossover_probability": float("inf")},
    {"point_mutation_probability": True},
    {"point_mutation_probability": 0.7, "crossover_probability": 0.4},
])
def test_invalid_operation_probabilities_fail(kwargs):
    """
    @brief 验证遗传操作概率无效时会明确报错。

    @param kwargs (dict) 可变关键字参数。
    """
    with pytest.raises(ValueError):
        options(**kwargs)
