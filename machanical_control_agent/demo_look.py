from __future__ import annotations

import json

from machanical_control_agent.control_agent import ControlAgent


def main() -> None:
    agent = ControlAgent()
    for index, cmd in enumerate(["look_left", "look_front", "look_right", "look_up", "look_down", "home"], start=1):
        request = {"request_id": f"demo-look-{index}", "cmd": cmd, "params": {}}
        print(json.dumps(agent.handle(request), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

