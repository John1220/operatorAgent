"""Derive candidate identity from Python syntax without loading candidate code."""
import ast
import hashlib


def _digest(node):
    return hashlib.sha256(ast.dump(node).encode()).hexdigest()


def _inline_launch_constants(wrapper):
    """Canonicalize single-assignment literals used only by a launch and its cdiv grid."""
    if any(not isinstance(s, (ast.Assign, ast.Expr, ast.Return, ast.Assert)) for s in wrapper.body):
        return
    calls = [s.value for s in wrapper.body if isinstance(s, ast.Expr)
             and isinstance(s.value, ast.Call) and isinstance(s.value.func, ast.Subscript)]
    if len(calls) != 1 or not isinstance(calls[0].func.slice, ast.Name):
        return
    call = calls[0]
    grid = call.func.slice.id
    sites = [kw.value for kw in call.keywords
             if kw.arg in ('BLOCK_M', 'BLOCK_N', 'BLOCK_K', 'num_stages', 'num_warps')]
    for stmt in wrapper.body:
        if (isinstance(stmt, ast.Assign) and len(stmt.targets) == 1
                and isinstance(stmt.targets[0], ast.Name) and stmt.targets[0].id == grid
                and isinstance(stmt.value, ast.Tuple)):
            sites.extend(axis.args[1] for axis in stmt.value.elts
                         if isinstance(axis, ast.Call) and isinstance(axis.func, ast.Attribute)
                         and axis.func.attr == 'cdiv' and len(axis.args) == 2)
    names = {n.id for n in sites if isinstance(n, ast.Name)}
    for stmt in list(wrapper.body):
        if (not isinstance(stmt, ast.Assign) or len(stmt.targets) != 1
                or not isinstance(stmt.targets[0], ast.Name) or stmt.targets[0].id not in names
                or not isinstance(stmt.value, ast.Constant) or type(stmt.value.value) is not int
                or stmt.value.value <= 0):
            continue
        name = stmt.targets[0].id
        refs = [n for n in ast.walk(wrapper) if isinstance(n, ast.Name)
                and n.id == name and n is not stmt.targets[0]]
        if (not refs or any(n not in sites or n.lineno <= stmt.lineno for n in refs)
                or any(isinstance(n, ast.arg) and n.arg == name for n in ast.walk(wrapper))):
            continue
        # No expression evaluation, reassignment, nested use or arbitrary constant folding.
        wrapper.body.remove(stmt)
        for node in ast.walk(wrapper):
            if isinstance(node, ast.keyword) and node.value in refs:
                node.value = ast.Constant(stmt.value.value)
            elif isinstance(node, ast.Call) and len(node.args) == 2 and node.args[1] in refs:
                node.args[1] = ast.Constant(stmt.value.value)


def _normalize(tree):
    # Canonicalize local bindings in ordinary kernel bodies. Do not rename
    # attributes, imported APIs, keyword names or words in strings.
    kernels = {n.func.value.id for n in ast.walk(tree) if isinstance(n, ast.Call)
               and isinstance(n.func, ast.Subscript) and isinstance(n.func.value, ast.Name)}
    internal = {fn.name: f'#kernel{i}' for i, fn in enumerate(tree.body)
                if isinstance(fn, ast.FunctionDef) and fn.name in kernels}
    for fn in tree.body:
        if not isinstance(fn, ast.FunctionDef):
            continue
        if any(isinstance(n, (ast.Lambda, ast.FunctionDef, ast.ClassDef, ast.Nonlocal, ast.Global))
               for stmt in fn.body for n in ast.walk(stmt)):
            continue
        fn.name = internal.get(fn.name, fn.name)
        names = {}
        for arg in (*fn.args.posonlyargs, *fn.args.args):
            names[arg.arg] = f'@{len(names)}'
            arg.arg = names[arg.arg]
        for stmt in fn.body:
            for node in ast.walk(stmt):
                if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Store):
                    names.setdefault(node.id, f'@{len(names)}')
        for stmt in fn.body:
            for node in ast.walk(stmt):
                if isinstance(node, ast.Name):
                    node.id = names.get(node.id, internal.get(node.id, node.id))


def _matmul(wrapper, call):
    """Recognize the static two-axis Triton launch, including its grid."""
    keys = ('BLOCK_M', 'BLOCK_N', 'BLOCK_K', 'num_stages', 'num_warps')
    args = {kw.arg: kw.value for kw in call.keywords}
    if (len(args) != len(call.keywords) or set(args) - set(keys)
            or not set(keys[:4]) <= set(args)
            or not all(isinstance(v, ast.Constant) and type(v.value) is int
                       and v.value > 0 for v in args.values())):
        return None
    config = {'num_warps': 4, **{k: v.value for k, v in args.items()}}
    if any(config[k] & (config[k]-1) for k in (*keys[:3], 'num_warps')):
        return None
    grid = call.func.slice
    if not isinstance(grid, ast.Name):
        return None
    grids = [n.value for n in ast.walk(wrapper) if isinstance(n, ast.Assign)
             and any(isinstance(t, ast.Name) and t.id == grid.id for t in n.targets)]
    if len(grids) != 1 or not isinstance(grids[0], ast.Tuple) or len(grids[0].elts) != 2:
        return None
    for axis, key in zip(grids[0].elts, keys):
        if (not isinstance(axis, ast.Call) or not isinstance(axis.func, ast.Attribute)
                or axis.func.attr != 'cdiv' or len(axis.args) != 2
                or not isinstance(axis.args[1], ast.Constant)
                or type(axis.args[1].value) is not int or axis.args[1].value != config[key]):
            return None
    for axis in grids[0].elts:
        axis.args[1] = ast.Constant(0)
    call.keywords = []
    return config


def _launch_parameters(wrapper, call, version):
    """Recognize literal launch options and simple local constants, never evaluate code."""
    keys = ('BLOCK_M', 'BLOCK_N', 'CHUNK', 'num_stages', 'num_warps')
    if version == 2:
        keys += ('BLOCK_K',)
    config = {}
    if any(kw.arg is None for kw in call.keywords):
        return config
    if not any(k.arg == 'num_warps' for k in call.keywords):
        call.keywords.append(ast.keyword(arg='num_warps', value=ast.Constant(4)))
    for kw in call.keywords:
        if kw.arg not in keys:
            continue
        node = kw.value
        if isinstance(node, ast.Name):
            bindings = [stmt.value for stmt in wrapper.body if isinstance(stmt, ast.Assign)
                        and len(stmt.targets) == 1 and isinstance(stmt.targets[0], ast.Name)
                        and stmt.targets[0].id == node.id]
            if len(bindings) != 1:
                continue
            node = bindings[0]
        if isinstance(node, ast.Constant) and type(node.value) is int and node.value > 0:
            config[kw.arg] = node.value
            node.value = 0
    return config


def identity(code, *, version=2):
    # Policy v3 changes admission only. Preserve every v2 identity key.
    if version == 3:
        version = 2
    tree = ast.parse(code)
    if version not in (1, 2):
        raise ValueError('Unknown candidate identity version')
    # v1 is retained for replay and tasks whose parent keys are already sealed.
    # Remove only actual docstrings, and keep them if explicitly inspected.
    if version == 2 and not any(
            isinstance(n, ast.Attribute) and n.attr == '__doc__'
            or isinstance(n, ast.Name) and n.id == '__doc__'
            or isinstance(n, ast.Constant) and n.value == '__doc__'
            for n in ast.walk(tree)):
        for node in ast.walk(tree):
            if (isinstance(node, (ast.Module, ast.FunctionDef, ast.AsyncFunctionDef))
                    and ast.get_docstring(node, clean=False) is not None):
                node.body.pop(0)
    if version == 2:
        for node in tree.body:
            if isinstance(node, ast.FunctionDef):
                _inline_launch_constants(node)
    _normalize(tree)
    key = _digest(tree)
    launches = [(fn, n) for fn in tree.body if isinstance(fn, ast.FunctionDef)
                for n in ast.walk(fn) if isinstance(n, ast.Call) and isinstance(n.func, ast.Subscript)]
    if len(launches) != 1:
        return dict(key=key)
    wrapper, call = launches[0]
    config = _matmul(wrapper, call)
    adapter = 'matmul_grid' if config else 'launch'
    if not config:
        config = _launch_parameters(wrapper, call, version)
    if not config:
        return dict(key=key)
    structure = _digest(tree)
    key = hashlib.sha256(repr((structure, sorted(config.items()))).encode()).hexdigest()
    return dict(key=key, structure=structure, config=config, adapter=adapter)


def _axis(parent, key):
    if parent.get('adapter') == 'matmul_grid' and key in ('BLOCK_M', 'BLOCK_N'):
        return 'output_tile'
    return key


def axes(parent):
    return sorted({_axis(parent, k) for k in parent.get('config', {})})


def direction(parent, child, *, version=2):
    if version in (2, 3):
        # A wrapper edit cannot hide two independently observable knob changes.
        shared = parent.get('config', {}).keys() & child.get('config', {}).keys()
        if len({_axis(parent, k) for k in shared if parent['config'][k] != child['config'][k]}) > 1:
            raise ValueError('Change one of ' + ', '.join(axes(parent)) + '.')
    if not child.get('config') or child.get('structure') != parent.get('structure'):
        return 'structure'
    changed = {_axis(parent, k) for k, value in child['config'].items()
               if value != parent['config'].get(k)}
    if len(changed) != 1:
        raise ValueError('Change one of ' + ', '.join(axes(parent)) + '.')
    return changed.pop()
