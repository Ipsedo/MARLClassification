# PostToolUse hook: format the edited Python file with the pinned pre-commit hooks.
file=$(python3 -c 'import json, sys; print(json.load(sys.stdin).get("tool_input", {}).get("file_path", ""))' 2>/dev/null)
case "$file" in *.py) ;; *) exit 0 ;; esac
[ -f "$file" ] || exit 0
[ -x .venv/bin/pre-commit ] || exit 0

for hook in trailing-whitespace end-of-file-fixer black isort; do
    .venv/bin/pre-commit run "$hook" --files "$file" >/dev/null 2>&1
done
true
