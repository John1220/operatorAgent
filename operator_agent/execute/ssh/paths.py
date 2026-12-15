"""远端路径处理：SSH 命令行里引用工作目录时的引号规则。

2026-12-08 从 `decide/quality_preflight.py` 下沉（原 `_remote_path`）。路径处理属于
SSH 执行层，不属于质量评测的判据；`decide` 那侧只解释回执。
"""
import shlex


def _remote_path(value):
    # Preserve the one documented remote-home prefix without evaluating shell
    # substitutions. All user-configurable remaining path characters are quoted.
    if not isinstance(value, str) or not value or '\x00' in value:
        raise ValueError('invalid remote work directory')
    return ('"$HOME"/' + shlex.quote(value[2:]) if value.startswith('~/')
            else shlex.quote(value))
