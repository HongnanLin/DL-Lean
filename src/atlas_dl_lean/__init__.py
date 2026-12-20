"""Reproducible, local checks for empirical research."""
__version__ = "1.0.1"


def record_eval(project, panel, predictions_path, **options):
    """Open a measured evaluation. Optional integrations load only on use."""
    from .core.receipt_sdk import record_eval as begin
    return begin(project, panel, predictions_path, **options)


def track_eval(project, **options):
    """Count attempts in a project ledger, including failures and interruptions."""
    from .core.ledger import track_eval as track
    return track(project, **options)
