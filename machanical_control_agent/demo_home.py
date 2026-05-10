from __future__ import annotations

import json

from machanical_control_agent.control_agent import ControlAgent


def main() -> None:
    agent = ControlAgent()
    for request in (
        {"request_id": "demo-home-1", "cmd": "home", "params": {}},
        {"request_id": "demo-home-2", "cmd": "get_status", "params": {}},
        {"request_id": "demo-home-3", "cmd": "stop", "params": {}},
    ):
        print(json.dumps(agent.handle(request), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

