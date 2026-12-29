"""Minimal example. Replace ToyEnv with your own replay adapter."""
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from tnb import Explainer, Step


class ToyEnv:
    """Succeeds only when the address zip is 17602."""
    def replay(self, actions):
        return any(a[0] == "modify_address" and a[1].get("zip") == "17602"
                   for a in actions)


failed = [
    Step("find_user", {"user_id": "u1"}, {"name": "Gab", "zip": "17602"}),
    Step("modify_address", {"user_id": "u1", "zip": "17601"}, {"ok": True}),
]
packet = Explainer(ToyEnv()).explain(failed, "change my zip to 17602")
print(packet.summary())
