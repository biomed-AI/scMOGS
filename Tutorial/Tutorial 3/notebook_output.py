"""Filter repetitive warnings and shorten local paths in tutorial output."""

from pathlib import Path
import re
import sys
import warnings


_KL_MESSAGE = "reduction: 'mean' divides the total loss"
# PYTHONWARNINGS uses colons as separators and matches a literal message prefix.
_KL_CHILD_FILTER = "ignore:reduction:UserWarning:torch.nn.functional"
_WARNING_PATH = re.compile(
    r"(?m)^(/[^\n]*?/)([^/\n]+:\d+: [\w.]*Warning:)"
)
_TRACEBACK_PATH = re.compile(r'(File ")/[^"\n]*/([^/"\n]+")')
_DEFAULT_FORMAT_WARNING = warnings.formatwarning


def _format_warning(message, category, filename, lineno, line=None):
    return _DEFAULT_FORMAT_WARNING(message, category, Path(filename).name, lineno, "")


def configure_notebook_warnings(environment):
    """Keep the PyTorch KL warning out of the kernel and subprocess logs."""
    warnings.filterwarnings(
        "ignore",
        message=re.escape(_KL_MESSAGE),
        category=UserWarning,
        module=r"^torch\.nn\.functional$",
    )
    warnings.formatwarning = _format_warning
    filters = environment.get("PYTHONWARNINGS", "").split(",")
    if not filters or filters[-1] != _KL_CHILD_FILTER:
        filters.append(_KL_CHILD_FILTER)
    environment["PYTHONWARNINGS"] = ",".join(item for item in filters if item)


def portable_log_text(value, repo_root, settings):
    """Format output for display while leaving the real command arguments intact."""
    paths = {
        str(repo_root): ".",
        sys.prefix: "<python_environment>",
    }
    named_paths = (
        ("OUTPUT_ROOT", "<output_directory>"),
        ("SIM_OUT", "<simulation_directory>"),
        ("ANALYSIS_OUT", "<analysis_directory>"),
        ("GSMAP_PYTHON", "<gsmap_python>"),
        ("RSCRIPT", "<rscript>"),
    )
    for name, label in named_paths:
        if name not in settings:
            continue
        path = Path(settings[name]).expanduser()
        if path.is_absolute():
            paths[str(path)] = label
        if name in {"OUTPUT_ROOT", "SIM_OUT", "ANALYSIS_OUT"}:
            paths[str((repo_root / path).resolve())] = label
    home = str(Path.home())
    if home != "/":
        paths.setdefault(home, "~")

    text = str(value)
    # Warning headers and traceback frames can originate outside known environments.
    text = _WARNING_PATH.sub(r"\2", text)
    text = _TRACEBACK_PATH.sub(r"\1\2", text)
    for path in sorted(paths, key=len, reverse=True):
        if path != "/":
            text = text.replace(path, paths[path])
    return text
