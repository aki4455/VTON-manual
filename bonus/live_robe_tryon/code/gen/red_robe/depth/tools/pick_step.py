"""The turning plan's task 4: picks a look's training step from turn_eval.py's numbers (train_turns.sh, step 3).

    python pick_step.py <turn_eval.json> [--live live] [--facing-drop 0.002] [--gain 0.003]

The kept steps are the labels s<step> (as train_turns.sh names them; others, like the live network, are left out).
The pick: the step with the best overlap on the turned held-out people (half-turned, side, back) among the steps whose
facing overlap is not below the live network's by more than --facing-drop. When even that step is not --gain above
the live network's turned overlap, the last step (the end of the training) instead: no step is picked for a
difference smaller than the numbers' own wobble. Prints the step's label, then why.
"""
import argparse
import json

TURNED, FACING = "turned (half-turned, side, back)", "facing"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("json")
    ap.add_argument("--live", default="live")
    ap.add_argument("--facing-drop", type=float, default=0.002)
    ap.add_argument("--gain", type=float, default=0.003)
    args = ap.parse_args()
    nets = json.load(open(args.json))["nets"]
    live = nets[args.live]
    steps = sorted((k for k in nets if k[:1] == "s" and k[1:].isdigit()), key=lambda k: int(k[1:]))
    if not steps:
        raise SystemExit("no kept steps (labels s<step>) in " + args.json)

    def o(k, group):
        return nets[k][group]["overlap"]

    ok = [k for k in steps if o(k, FACING) >= live[FACING]["overlap"] - args.facing_drop]
    best = max(ok, key=lambda k: o(k, TURNED)) if ok else None
    facts = lambda k: (f"turned {o(k, TURNED):.3f}, facing {o(k, FACING):.3f}, all {o(k, 'all'):.3f} (the live network: "
                       f"turned {live[TURNED]['overlap']:.3f}, facing {live[FACING]['overlap']:.3f}, all {live['all']['overlap']:.3f})")
    if best and o(best, TURNED) >= live[TURNED]["overlap"] + args.gain:
        print(best, "the best on the turned people of", len(steps), "kept steps:", facts(best))
    else:
        print(steps[-1], f"the last step: no kept step is {args.gain} above the live network on the turned people "
              f"without the facing ones {args.facing_drop} worse;", facts(steps[-1]))


if __name__ == "__main__":
    main()
