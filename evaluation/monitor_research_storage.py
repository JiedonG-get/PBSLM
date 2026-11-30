"""Record disk headroom and owned process residency throughout the long experiment."""

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import shutil
from time import sleep


def process(pid):
    directory = Path("/proc", str(pid))
    try:
        stat = (directory / "stat").read_text().rsplit(") ", 1)[-1].split()
        alive = stat[0] != "Z"
        status = (directory / "status").read_text().splitlines()
        resident = next((int(row.split()[1]) * 1024 for row in status if row.startswith("VmRSS:")), 0)
        return {"pid": pid, "alive": alive, "resident_bytes": resident}
    except FileNotFoundError:
        return {"pid": pid, "alive": False, "resident_bytes": 0}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--pid", type=int, nargs="+", required=True)
    parser.add_argument("--minimum-free-gib", type=float, default=12.)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    while True:
        disk = shutil.disk_usage(args.root)
        processes = [process(pid) for pid in args.pid]
        row = {"utc": datetime.now(timezone.utc).isoformat(), "disk_total_bytes": disk.total,
               "disk_used_bytes": disk.used, "disk_free_bytes": disk.free, "processes": processes,
               "headroom_below_target": disk.free < args.minimum_free_gib * (1 << 30)}
        pending = args.output / "status.tmp"
        pending.write_text(json.dumps(row, indent=2) + "\n")
        pending.replace(args.output / "status.json")
        with (args.output / "metrics.jsonl").open("a", encoding="utf-8", buffering=1) as records:
            records.write(json.dumps(row) + "\n")
        if row["headroom_below_target"]:
            print(row, flush=True)
        if not any(item["alive"] for item in processes):
            return
        sleep(60)


if __name__ == "__main__":
    main()
