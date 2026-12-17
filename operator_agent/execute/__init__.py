"""execute 层：见 docs/design/repo-slimming-20261031.md。"""


def __getattr__(name):
    # Historical experiment imports. Avoid loading GPU lease code in unrelated backends.
    if name in ('shared_gpu', 'search_identity'):
        from importlib import import_module
        return import_module(f'.search_policy.{name}', __name__)
    raise AttributeError(name)
