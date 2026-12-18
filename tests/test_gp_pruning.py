from vnpy.alpha.mining.ga.ga_config import EvolutionConfig
from vnpy.alpha.mining.ga.ga_population import Fitness
from vnpy.alpha.mining.ga.ga_warm_start import WarmStartEvolutionEngine
from vnpy.alpha.mining.mining_config import SearchSpace


class Scorer:
    def __init__(self, child_ic=0.099):
        """
        @brief 保存该替身评分器使用的候选得分。

        @param child_ic (float)
        """
        self.child_ic = child_ic
        self.calls = []

    def score(self, tree, *, holdout=False):
        """
        @brief 按测试定义返回公式的适应度。

        @param tree (Node)
        @param holdout (bool)
        """
        assert not holdout
        formula = tree.to_formula()
        self.calls.append(formula)
        if formula == "close":
            return Fitness(0.11, self.child_ic, 20, 1.0)
        return Fitness(0.10, 0.10, 20, 1.0)


def make_engine(scorer, limit=8):
    """
    @brief 组装用于验证模板剪枝的遗传搜索引擎。

    @param scorer (Scorer)
    @param limit (int)
    """
    config = EvolutionConfig(strategy="warm_start", population_size=4, elite_size=1,
                             tournament_size=2, min_days=2, pruning_max_evaluations=limit)
    return WarmStartEvolutionEngine(SearchSpace(fields=("close",), windows=(1,)),
                                    config, scorer,
                                    seed_alphas=({"name": "x", "formula": "Mean(close, 1)"},))


def test_pruning_selects_simpler_training_candidate():
    """
    @brief 验证训练评分允许用更简单的候选作为模板。
    """
    scorer = Scorer()
    engine = make_engine(scorer)
    seed = engine._admit_seed(0, engine.seed_alphas[0])
    result, report = engine._prune_seed(seed)
    assert result.candidate.formula == "close"
    assert result.parents == (seed.candidate.fingerprint,)
    assert report["selected"] and report["evaluated"] <= 8


def test_pruning_rejects_direction_change_and_can_be_disabled():
    """
    @brief 验证剪枝拒绝导致方向反转的候选，并可按配置禁用。
    """
    engine = make_engine(Scorer(child_ic=-0.1))
    seed = engine._admit_seed(0, engine.seed_alphas[0])
    assert engine._prune_seed(seed)[0] is seed
    disabled = make_engine(Scorer(), limit=0)
    seed = disabled._admit_seed(0, disabled.seed_alphas[0])
    assert disabled._prune_seed(seed) == (seed, {"evaluated": 0, "selected": False,
                                               "original": seed.candidate.formula,
                                               "result": seed.candidate.formula})


def test_run_retains_original_and_evolves_the_selected_template():
    """
    @brief 验证运行记录保留原始模板，并用剪枝选中的结构继续进化。
    """
    engine = make_engine(Scorer())
    events = []
    history = engine.run(lambda _, created, summary: events.extend(created))
    assert {item.candidate.formula for item in history} >= {"close", "ts_mean(close, 1)"}
    assert {item.origin for item in events} >= {"seed", "pruning"}
    assert engine.seed_runs[0]["pruning"]["selected"]
    assert engine.seed_runs[0]["seed_formula"] == "close"
