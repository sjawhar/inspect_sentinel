"""Write `src/inspect_sentinel/sidecar/read_members.json`: the members of each API's request and reply that inspect_ai's converters give a judge model, by reading the bodies of `tests/sidecar/data/body-members.json.gz` with nothing added.

`tests/sidecar/test_unread.py` fails where the file isn't what this writes. Run it when a converter reads more or less than it did, or after `scripts/generate_body_members.py`: `python -m scripts.generate_read_members`.
"""

from __future__ import annotations

import json
from pathlib import Path

from tests.sidecar.test_unread import members_read

OUT = Path(__file__).parent.parent / "src/inspect_sentinel/sidecar/read_members.json"


def main() -> None:
    read: dict[str, list[str]] = {}
    for api in ("anthropic", "chat", "responses", "google"):
        read[f"{api} requests"], read[f"{api} replies"] = members_read(api)
    OUT.write_text(json.dumps(read, indent=1) + "\n")


if __name__ == "__main__":
    main()
