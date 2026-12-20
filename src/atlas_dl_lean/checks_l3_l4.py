"""Stable exports for registered split, statistical and vault APIs."""
from .core.split_audit import (
    SOURCE_GROUPS, DEFAULT_GROUPS, TEXT_FIELDS, _sha256_file, _load_rows, _source_values,
    _norm_text, _extract_sql_tables, _dhash_image, run_split_audit,
)
from .core.stats import _holm_bonferroni, _bh_fdr, _cluster_summary, score_interval, run_stats_check
from .engines.l3_sealed import (
    _vault_path, _load_vault, _save_vault, sealed_test_register, sealed_test_access, sealed_test_status,
)
