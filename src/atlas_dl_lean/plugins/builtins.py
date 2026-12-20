"""Only these trusted handlers can be addressed by a persisted receipt."""
from ..core.integrity import require
from ..core.plugin_api import Registry, ScorerPlugin, TaskPlugin

TEMPORAL = ("temporal_mr", "temporal_hl")


def split_check(*paths):
    from ..core import split_audit as split
    rows = [split._load_rows(p) for p in paths]
    keys = tuple(split.DEFAULT_GROUPS) + tuple(split.TEXT_FIELDS)
    require(all(rows) and any(all(all(split._norm_text(r.get(k)) and
            (k not in ("question","prompt","input","text") or len(split._norm_text(r.get(k))) >= 12)
            for r in part) for part in rows) for k in keys), "no complete shared split field")
    return split.run_split_audit(*paths)


def scan(*paths):
    from ..engines import l1_l2
    require(all(p.suffix in (".py",".sh") for p in paths), "list exact .py/.sh files, not directories or parser commands")
    report = l1_l2.run_eval_mutate(scan_files=[str(p) for p in paths])
    require(report["static_scan"]["files_scanned"] == len(paths), "incomplete static scan")
    return report


def _native(name):
    def replay(*paths):
        from ..engines import l1_replay
        return l1_replay.run(name, list(paths))
    return replay


def _scoop(snapshot, card, review):
    from ..core.documents import loads
    from ..engines.l0_scoop_check import adjudicate
    return adjudicate(*(loads(p.read_bytes()) for p in (card,snapshot,review)))


def _shortcuts(*paths):
    from ..engines.l2_shortcut_audit import audit_files
    return audit_files(*paths)


def build():
    from ..engines import l1_l2, l2_single, l2_paired
    from ..core.stats import run_stats_check
    from . import qvhighlights

    def prompt(name, *paths):
        from . import prompt_arena
        require(len(paths) >= 4, 'need a locked spec, panel and at least two prediction files')
        return getattr(prompt_arena, name)(*paths)

    registered = Registry()
    for name, count, layer, function in [
        ("scoop_check", 3, "L0", _scoop),
        ("shortcut_audit", 3, "L2", _shortcuts),
        ("eq_check", 3, "L1", _native("eq_check")),
        ("grad_check", 2, "L1", _native("grad_check")),
        ("traincheck", 1, "L1", l1_l2.run_traincheck),
        ("eval_mutate", None, "L2", scan),
        ("parser_check", 2, "L2", _native("parser_check")),
        ("metamorphic", 1, "L2", l1_l2.run_metamorphic_check),
        ("paired_exact", 3, "L2", l2_paired.score),
        ("paired_mean", 3, "L2", l2_paired.mean),
        ("single_exact", 2, "L2", lambda *args:l2_single.score(*args,exact=True)),
        ("single_mean", 2, "L2", lambda *args:l2_single.score(*args,exact=False)),
        ("temporal_mr", 2, "L2", lambda *args:qvhighlights.score(*args,saliency=False)),
        ("temporal_hl", 2, "L2", lambda *args:qvhighlights.score(*args,saliency=True)),
        ("split_audit", 2, "L3", split_check),
        ("stats_check", 1, "L3", run_stats_check),
        ("ceiling_probe", 4, "L2", lambda *args:prompt('ceiling', *args)),
        ("template_shift", None, "L2", lambda *args:prompt('shift', *args)),
    ]:
        registered.register(ScorerPlugin(name, count, function, layer))
    for name, fields in (("evaluation", ("panel","development","evaluator")),
                         ("inference", ("implementation","reference")),
                         ("trainable", ("implementation","reference"))):
        registered.register(TaskPlugin(name, fields))
    return registered.seal()
