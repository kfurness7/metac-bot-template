"""Runs one piece of code inside the box. Reads it from standard input."""

import ast
import json
import sys
import traceback

sys.path.insert(0, "/opt/bot")


def main() -> int:
    job = json.load(sys.stdin)
    import forecast

    forecast._set_question(job.get("question") or {})
    space = {"__name__": "__main__"}
    space.update({name: getattr(forecast, name) for name in forecast.__all__})
    code = job.get("code") or ""
    try:
        tree = ast.parse(code, "code.py")
        last = None
        if tree.body and isinstance(tree.body[-1], ast.Expr):
            last = ast.Expression(tree.body.pop().value)
        exec(compile(tree, "code.py", "exec"), space)
        if last is not None:
            value = eval(compile(last, "code.py", "eval"), space)
            if value is not None:
                print(value)
    except SystemExit:
        pass
    except BaseException:
        kind, error, trace = sys.exc_info()
        lines = [f for f in traceback.extract_tb(trace) if f.filename == "code.py"]
        where = f" (line {lines[-1].lineno})" if lines else ""
        print(f"{kind.__name__}{where}: {str(error)[:600]}")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
