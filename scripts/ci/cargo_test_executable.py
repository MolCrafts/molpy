"""Print the test executable from Cargo's JSON message stream for llvm-cov."""

import json
import sys

if __name__ == "__main__":
    executable = None
    for line in sys.stdin:
        try:
            message = json.loads(line)
        except json.JSONDecodeError:
            continue
        if (
            message.get("reason") == "compiler-artifact"
            and message.get("executable")
            and (message.get("profile") or {}).get("test")
        ):
            executable = message["executable"]

    if executable is None:
        sys.exit("no instrumented test executable")
    print(executable)
