"""Print the test executables from Cargo's JSON message stream for llvm-cov, one per line."""

import json
import sys

if __name__ == "__main__":
    executables = []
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
            executables.append(message["executable"])

    if not executables:
        sys.exit("no instrumented test executable")
    print("\n".join(executables))
