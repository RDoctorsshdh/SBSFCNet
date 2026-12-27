"""Run the existing dataset test entrypoint and audit actual TTA model calls."""

import argparse
import json
from pathlib import Path
import runpy
import sys

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", choices=("vaihingen", "potsdam"), required=True)
    parser.add_argument("-c", required=True)
    parser.add_argument("-o", required=True)
    parser.add_argument("-t", choices=("d4", "lr"), required=True)
    args = parser.parse_args()
    expected = {"vaihingen": "d4", "potsdam": "lr"}[args.dataset]
    if args.t != expected:
        raise ValueError("Unexpected TTA for " + args.dataset)

    import torch
    import ttach

    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    original = ttach.SegmentationTTAWrapper
    audits = []

    class AuditedTTA(original):
        def __init__(self, model, transforms, *positional, **keywords):
            super().__init__(model, transforms, *positional, **keywords)
            self.audit = dict(mode=args.t, transforms=len(list(transforms)),
                              batches=0, images=0, inner_forward_calls=0,
                              observed_input_sizes=set())
            audits.append(self.audit)
            def count_inner(module, inputs):
                self.audit["inner_forward_calls"] += 1
                self.audit["observed_input_sizes"].add(tuple(inputs[0].shape[-2:]))
            model.register_forward_pre_hook(count_inner)
            print("TTA_ENABLED " + json.dumps({"mode": args.t,
                  "transforms": self.audit["transforms"]}), flush=True)

        def forward(self, image, *positional, **keywords):
            self.audit["batches"] += 1
            self.audit["images"] += image.shape[0]
            return super().forward(image, *positional, **keywords)

    ttach.SegmentationTTAWrapper = AuditedTTA
    script = REPO / (args.dataset + "_test.py")
    sys.argv = [str(script), "-c", args.c, "-o", args.o, "-t", args.t]
    print("TEST_COMMAND " + " ".join(sys.argv), flush=True)
    runpy.run_path(str(script), run_name="__main__")
    assert len(audits) == 1, "The requested TTA wrapper was not constructed"
    audit = audits[0]
    assert audit["transforms"] == (40 if args.t == "d4" else 4), audit
    assert audit["batches"] > 0
    assert audit["inner_forward_calls"] == audit["batches"] * audit["transforms"], audit
    audit["observed_input_sizes"] = sorted(audit["observed_input_sizes"])
    audit["verified"] = True
    print("TTA_AUDIT " + json.dumps(audit), flush=True)


if __name__ == "__main__":
    main()
