# Interactive test windows

The user works on a multi-monitor desktop. Engine runs and visible tests must open
on the leftmost screen and must not steal keyboard focus or cover the working
screen.

- Launch native graphical executables through `python3 fidgets/tools/run_test.py -- COMMAND [ARGS...]`
  from the repository root (use `tools/run_test.py` when already inside `fidgets`).
- Browser test scripts use `tests/browser_launch.cjs` automatically. Retain that
  helper when adding or modifying visible Playwright launches.
- Do not bypass the policy to troubleshoot a test. If placement/focus suppression
  cannot be established, use a genuinely headless test or fix the launcher first.
- Keep the development webserver running for user testing. The window policy is
  for agent-launched runs; do not move or change focus on the user's own windows.
