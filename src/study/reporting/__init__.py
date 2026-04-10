"""Console, table, plot, and report helpers."""

from study.reporting.artifacts import (
    save_dataframe_csv,
    save_manifest,
    save_markdown_report,
    save_named_tables,
    slugify,
)
from study.reporting.console import (
    print_banner,
    print_kv_block,
    print_section,
    print_step_footer,
    print_step_header,
    print_warning_block,
)
from study.reporting.logging_utils import get_logger, setup_logging, setup_run_logging
from study.reporting.plots import save_default_research_figures
from study.reporting.report_builder import save_appendix_report, save_betting_report
from study.reporting.tables import (
    TableConfig,
    display_dataframe,
    display_summary_stats,
    print_table,
    set_title_suffix,
)

__all__ = [
    "TableConfig",
    "display_dataframe",
    "display_summary_stats",
    "get_logger",
    "print_banner",
    "save_dataframe_csv",
    "save_default_research_figures",
    "save_appendix_report",
    "save_betting_report",
    "save_manifest",
    "save_markdown_report",
    "save_named_tables",
    "slugify",
    "print_kv_block",
    "print_section",
    "print_step_footer",
    "print_step_header",
    "print_table",
    "print_warning_block",
    "set_title_suffix",
    "setup_logging",
    "setup_run_logging",
]
