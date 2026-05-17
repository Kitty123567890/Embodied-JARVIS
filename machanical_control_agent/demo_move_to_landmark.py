from __future__ import annotations

import json

from machanical_control_agent.control_agent import ControlAgent


def main() -> None:
    agent = ControlAgent()
    request = {
        "request_id": "demo-landmark-1",
        "cmd": "move_to_landmark",
        "params": {
            "landmark": {"type": "camera_point", "position": [0.12, -0.03, 0.40]},
            "speed": 0.2,
        },
    }
    print(json.dumps(agent.handle(request), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

