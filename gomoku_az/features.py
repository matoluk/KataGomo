"""KataGo's improvements over classic AlphaZero, each one as a switch.

Presets:  az        every switch off (the baseline)
          katagomo  on what KataGomo (branch Gom2026) turns on for this kind of run
Numbers are the item numbers used in README.md.

Symmetry augmentation and the win/loss/draw value head are always on. Hyper-parameters
that are not improvements (cpuct, move temperature, visits, noise weight) are the same
in every preset and live in scripts/selfplay_freestyle15.cfg.
"""
from typing import NamedTuple


class Feature(NamedTuple):
    num: int
    name: str
    katagomo: bool      # on in the "katagomo" preset
    off: dict           # settings used when off
    on: dict            # settings used when on
    what: str


def cfg(**kv):          # self-play config keys
    return {f"cfg:{k}": v for k, v in kv.items()}


def train(**kv):        # train.py arguments
    return {"train:-" + k.replace("_", "-"): v for k, v in kv.items()}


FEATURES = [
    Feature(1, "playout-cap", False, cfg(cheapSearchProb=0.0), cfg(cheapSearchProb=0.75),
            "playout cap randomization"),
    Feature(2, "forced-playouts", True,
            cfg(rootDesiredPerChildVisitsCoeff=0, rootPolicyTargetPruning="false"),
            cfg(rootDesiredPerChildVisitsCoeff=2, rootPolicyTargetPruning="true"),
            "forced playouts and policy target pruning"),
    Feature(3, "policy-surprise", True, cfg(policySurpriseDataWeight=0.0), cfg(policySurpriseDataWeight=0.5),
            "policy surprise weighting"),
    Feature(4, "value-surprise", True, cfg(valueSurpriseDataWeight=0.0), cfg(valueSurpriseDataWeight=0.1),
            "value surprise weighting"),
    Feature(5, "reduce-visits", True, cfg(reduceVisits="false"), cfg(reduceVisits="true"),
            "fewer visits in decided positions"),
    Feature(6, "asym-playouts", True, cfg(normalAsymmetricPlayoutProb=0.0), cfg(normalAsymmetricPlayoutProb=0.1),
            "games with unequal visits"),
    Feature(7, "policy-init", True, cfg(initGamesWithPolicy="false"), cfg(initGamesWithPolicy="true"),
            "first moves sampled from the raw policy"),
    Feature(8, "side-positions", True, cfg(sidePositionProb=0.0), cfg(sidePositionProb=0.02),
            "extra training positions off the game line"),
    Feature(9, "shaped-noise", True, cfg(rootShapedDirichletNoise="false"), cfg(rootShapedDirichletNoise="true"),
            "shaped Dirichlet noise"),
    Feature(10, "root-temperature", True,
            cfg(rootPolicyTemperature=1.0, rootPolicyTemperatureEarly=1.0),
            cfg(rootPolicyTemperature=1.2, rootPolicyTemperatureEarly=1.8),
            "root policy temperature"),
    Feature(11, "policy-temperature", True, cfg(nnPolicyTemperature=1.0), cfg(nnPolicyTemperature=1.1),
            "policy temperature at every node"),
    Feature(12, "root-symmetries", True, cfg(rootNumSymmetriesToSample=1), cfg(rootNumSymmetriesToSample=4),
            "root policy averaged over symmetries"),
    Feature(13, "fpu", True,
            cfg(fpuReductionMax=0.0, rootFpuReductionMax=0.0, fpuParentWeightByVisitedPolicy="false"),
            cfg(fpuReductionMax=0.2, rootFpuReductionMax=0.0, fpuParentWeightByVisitedPolicy="true"),
            "first play urgency reduction (off: unvisited move = parent's value)"),
    Feature(14, "value-weighting", True, cfg(valueWeightExponent=0.0), cfg(valueWeightExponent=0.25),
            "bad subtrees get less weight"),
    Feature(15, "graph-search", True, cfg(useGraphSearch="false"), cfg(useGraphSearch="true"),
            "graph search over transpositions"),
    Feature(16, "lcb", True, cfg(useLcbForSelection="false"), cfg(useLcbForSelection="true"),
            "lower confidence bound move choice"),
    Feature(17, "dynamic-cpuct", False, cfg(cpuctUtilityStdevScale=0.0), cfg(cpuctUtilityStdevScale=0.85),
            "cpuct scaled by value variance"),
    Feature(18, "subtree-bias", False, cfg(subtreeValueBiasFactor=0.0), cfg(subtreeValueBiasFactor=0.45),
            "subtree value bias correction"),
    Feature(19, "noise-pruning", False, cfg(useNoisePruning="false"), cfg(useNoisePruning="true"),
            "noise pruning in the backup"),
    Feature(21, "opponent-policy", True, train(opponent_policy_loss_scale=0.0), train(opponent_policy_loss_scale=1.0),
            "opponent reply target"),
    Feature(22, "soft-policy", True, train(soft_policy_weight_scale=0.0), train(soft_policy_weight_scale=8.0),
            "soft policy target"),
    Feature(23, "td-value", True, train(td_value_loss_scales="0,0,0"), train(td_value_loss_scales="0.6,0.6,0.6"),
            "short-horizon value targets"),
    Feature(24, "future-position", True, train(futurepos_loss_scale=0.0), train(futurepos_loss_scale=1.0),
            "future board position target"),
    Feature(27, "global-pooling", True, {"net:gpool": False}, {"net:gpool": True},
            "global pooling in the trunk and policy head"),
    Feature(28, "fixup", True, {"net:fixup": False}, {"net:fixup": True},
            "fixup initialization instead of batch norm"),
    Feature(30, "fson-mish", False, {"net:fson": False}, {"net:fson": True},
            "fixed scaling + one batch norm, mish (replaces the choice made by fixup)"),
    Feature(31, "swa", True,
            {**train(swa_scale=1.0), "export:swa": False},
            {**train(swa_scale=4.0), "export:swa": True},
            "exported net is an average of weight snapshots"),
    Feature(32, "lookahead", True,
            train(lookahead_alpha=1.0),
            train(lookahead_alpha=0.5, lookahead_k=6),
            "lookahead optimizer"),
    Feature(33, "growing-window", True,
            {"window:expand": 1.0, "window:exponent": 1.0, "window:capped": True},
            {"window:expand": 0.3, "window:exponent": 0.8, "window:capped": False},
            "data window grows sublinearly (off: newest --window rows)"),
]
BY_NAME = {f.name: f for f in FEATURES}
PRESETS = {"az": set(), "katagomo": {f.name for f in FEATURES if f.katagomo}}


def resolve(preset, on=(), off=()):
    """Return (names of the features that are on, merged settings)."""
    unknown = [n for n in [*on, *off] if n not in BY_NAME]
    if unknown:
        raise SystemExit(f"unknown feature(s) {unknown}; known: {', '.join(BY_NAME)}")
    if set(on) & set(off):
        raise SystemExit(f"both on and off: {sorted(set(on) & set(off))}")
    enabled = (PRESETS[preset] | set(on)) - set(off)
    settings = {}
    for f in FEATURES:
        settings.update(f.on if f.name in enabled else f.off)
    return sorted(enabled, key=lambda n: BY_NAME[n].num), settings


def net_name(size, settings):
    """Name in python/modelconfigs.py for a size such as b6c96."""
    plain = "" if settings["net:gpool"] else "ng"
    norm = "-fson-mish" if settings["net:fson"] else "" if settings["net:fixup"] else "-bn"
    return size + plain + norm


if __name__ == "__main__":
    print(f"{'#':>2}  {'switch':18} {'az':4} {'katagomo':8}  meaning")
    for f in FEATURES:
        print(f"{f.num:>2}  {f.name:18} {'off':4} {'on' if f.katagomo else 'off':8}  {f.what}")
