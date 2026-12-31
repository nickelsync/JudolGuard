"""JudolGuard ML pipeline CLI."""
from __future__ import annotations
import argparse, platform
import pandas as pd
from ml.pipeline import audit as audit_stage
from ml.pipeline import merge_clean_eda as combined_stage
from ml.pipeline import phase1 as phase1_stage
from ml.pipeline import phase2 as phase2_stage
from ml.pipeline import export as export_stage
from ml.pipeline import train_v2 as v2_stage
from ml.pipeline import train_v3 as v3_stage
from ml.pipeline import train_v4 as v4_stage
from ml.pipeline import train_v4_1 as v4_1_stage
from ml.pipeline import train_v4_2 as v4_2_stage

def main() -> int:
    p = argparse.ArgumentParser(prog="python -m ml.pipeline.run")
    p.add_argument("--stage", required=True,
                   choices=["load", "audit", "combined", "clean", "eda",
                            "split", "baseline", "phase1",
                            "exp23", "tune", "final", "exp4", "all", "export", "export-report",
                            "v2", "v3", "v4", "v4.1", "v4.2"])
    args = p.parse_args()
    print(f"python {platform.python_version()} | pandas {pd.__version__} | stage {args.stage}", flush=True)
    if args.stage in ("load", "audit"):
        return audit_stage.main()
    if args.stage in ("split", "baseline", "phase1"):
        return phase1_stage.main()
    if args.stage == "v2":
        return v2_stage.main()
    if args.stage == "v3":
        return v3_stage.main()
    if args.stage == "v4":
        return v4_stage.main()
    if args.stage == "v4.1":
        return v4_1_stage.main()
    if args.stage == "v4.2":
        return v4_2_stage.main()
    if args.stage in ("export", "export-report"):
        return export_stage.main(args.stage)
    if args.stage in ("exp23", "tune", "final", "exp4", "all"):
        return phase2_stage.main(args.stage)
    return combined_stage.main()

if __name__ == "__main__":
    raise SystemExit(main())
