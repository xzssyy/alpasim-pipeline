"""Fixed stage dispatch for vendor-specific Python environments."""

import sys
from pathlib import Path

# Vendor Python runs this file directly without the project's editable install.
# The parent package is src in a checkout and alpasim_pipeline in a wheel.
if not __package__:
    __package__ = ".".join(Path(__file__).resolve().parts[-3:-1])

from ..pipeline.artifacts import read


def execute(task, request):
    if task == "driver-check":
        from ..simulation.rollout import probe_driver

        probe_driver(request)
    elif task == "closed-loop":
        from ..simulation.rollout import execute_rollout

        execute_rollout(request)
    elif task == "reader":
        from ..simulation.reader import validate_artifact

        validate_artifact(request["usdz"], request["output"], expected=request.get("expected"))
    elif task == "ncore":
        from ..data.ncore import write_sequence

        args = Path(request["manifest"]), Path(request["output"])
        write_sequence(*args, camera_only=request.get("camera_only", False))
    elif task == "segment":
        from ..data.segmentation import segment

        segment(
            Path(request["manifest"]),
            Path(request["output"]),
            Path(request["weights"]),
            batch_size=request["batch_size"],
            device=request["device"],
        )
    elif task == "semantics":
        from ..data.segmentation import write_semantics

        write_semantics(Path(request["manifest"]), Path(request["labels"]), Path(request["ncore"]))
    elif task == "render":
        from ..simulation.replay import render

        render(request["usdz"], request["output"], request["cameras"], request["frames"])
    else:
        raise ValueError(f"Unknown worker stage: {task}")


if __name__ == "__main__":
    execute(sys.argv[1], read(sys.argv[2]))
