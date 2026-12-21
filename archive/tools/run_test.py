#!/usr/bin/env python3
"""Launch visible Linux tests on the leftmost monitor without accepting focus."""
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import sys


def configuration():
    if sys.platform != 'linux' or not os.environ.get('DISPLAY'):
        raise RuntimeError('Visible tests require an X11 display for the no-focus window policy')
    monitors = subprocess.check_output(['xrandr', '--listmonitors'], text=True)
    positions = [(int(x), int(y)) for x, y in re.findall(
        r'\d+/\d+x\d+/\d+([+-]\d+)([+-]\d+)', monitors)]
    if not positions:
        raise RuntimeError('Cannot determine the leftmost monitor; refusing an unmanaged visible test')
    x, y = min(positions)
    x, y = x + 64, y + 64
    source = Path(__file__).with_name('test_window_guard.c').resolve()
    digest = hashlib.sha256(source.read_bytes()).hexdigest()[:16]
    directory = source.parent.parent / 'build' / 'test-window'
    directory.mkdir(parents=True, exist_ok=True)
    library = directory / f'guard-{digest}.so'
    if not library.exists():
        temporary = library.with_suffix(f'.{os.getpid()}.tmp')
        subprocess.run(['cc', '-shared', '-fPIC', '-O2', '-Wall', '-Wextra', '-Werror',
                        '-o', str(temporary), str(source), '-lX11', '-lxcb', '-ldl'], check=True)
        temporary.replace(library)
    env = dict(os.environ)
    env['FIDGETS_TEST_ORIGINAL_PRELOAD'] = env.get('LD_PRELOAD', '')
    env['LD_PRELOAD'] = str(library) + (':' + env['LD_PRELOAD'] if env.get('LD_PRELOAD') else '')
    env['FIDGETS_TEST_WINDOW_X'], env['FIDGETS_TEST_WINDOW_Y'] = str(x), str(y)
    env.pop('WAYLAND_DISPLAY', None)
    env.pop('XDG_ACTIVATION_TOKEN', None)
    env.pop('DESKTOP_STARTUP_ID', None)
    return {'env': env, 'args': ['--ozone-platform=x11', f'--window-position={x},{y}']}


if __name__ == '__main__':
    try:
        result = configuration()
        if sys.argv[1:] == ['--browser-options']:
            print(json.dumps(result))
        else:
            command = sys.argv[1:]
            if command[:1] == ['--']:
                command = command[1:]
            if not command:
                raise RuntimeError('Usage: run_test.py -- COMMAND [ARGS...]')
            os.execvpe(command[0], command, result['env'])
    except (RuntimeError, OSError, subprocess.CalledProcessError) as error:
        sys.exit(str(error))
