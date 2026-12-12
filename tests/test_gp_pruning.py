from vnpy.alpha.mining.ga.ga_config import EvolutionConfig
from vnpy.alpha.mining.ga.ga_population import Fitness
from vnpy.alpha.mining.ga.ga_warm_start import WarmStartEvolutionEngine
from vnpy.alpha.mining.mining_config import SearchSpace


class Scorer:
    def __init__(self, child_ic=0.099):
        self.child_ic = child_ic
        self.calls = []

    def score(self, tree, *, holdout=False):
        assert not holdout
        formula = tree.to_formula()
        self.calls.append(formula)
        if formula == "close":
            return Fitness(0.11, self.child_ic, 20, 1.0)
        return Fitness(0.10, 0.10, 20, 1.0)


def make_engine(scorer, limit=8):
    config = EvolutionConfig(strategy="warm_start", population_size=4, elite_size=1,
                             tournament_size=2, min_days=2, pruning_max_evaluations=limit)
    return WarmStartEvolutionEngine(SearchSpace(fields=("close",), windows=(1,)),
                                    config, scorer,
                                    seed_alphas=({"name": "x", "formula": "Mean(close, 1)"},))


def test_pruning_selects_simpler_training_candidate():
    scorer = Scorer()
    engine = make_engine(scorer)
    seed = engine._admit_seed(0, engine.seed_alphas[0])
    result, report = engine._prune_seed(seed)
    assert result.candidate.formula == "close"
    assert result.parents == (seed.candidate.fingerprint,)
    assert report["selected"] and report["evaluated"] <= 8


def test_pruning_rejects_direction_change_and_can_be_disabled():
    engine = make_engine(Scorer(child_ic=-0.1))
    seed = engine._admit_seed(0, engine.seed_alphas[0])
    assert engine._prune_seed(seed)[0] is seed
    disabled = make_engine(Scorer(), limit=0)
    seed = disabled._admit_seed(0, disabled.seed_alphas[0])
    assert disabled._prune_seed(seed) == (seed, {"evaluated": 0, "selected": False,
                                               "original": seed.candidate.formula,
                                               "result": seed.candidate.formula})


def test_run_retains_original_and_evolves_the_selected_template():
    engine = make_engine(Scorer())
    events = []
    history = engine.run(lambda _, created, summary: events.extend(created))
    assert {item.candidate.formula for item in history} >= {"close", "ts_mean(close, 1)"}
    assert {item.origin for item in events} >= {"seed", "pruning"}
    assert engine.seed_runs[0]["pruning"]["selected"]
    assert engine.seed_runs[0]["seed_formula"] == "close"
