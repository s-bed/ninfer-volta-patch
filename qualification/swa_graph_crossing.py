#!/usr/bin/env python3
"""Check two cold graph-enabled 35B DFlash2 completions across the full 2048-token ring.

Run under qualification/window.py with --build PATH --model PATH. The guard supplies EVIDENCE.
--build-only checks the probe compiler and CUDA driver library without starting a server.
The probe synchronizes the proposal stream. Use an uninstrumented binary run for speed.
"""
import argparse
import ctypes
import hashlib
import json
import os
from pathlib import Path
import re
import shlex
import subprocess
from types import SimpleNamespace

import decode
import measure

HERE = Path(__file__).resolve().parent
GRAPH = re.compile(r"^SWA_PROPOSAL_GRAPH (short|full|hmma) (0x[0-9a-f]+) frontier=(-?\d+) width=(\d+)$", re.M)


def check_replays(log, fixed_follow=False):
    rows = [(mode, handle, int(frontier), int(width)) for mode, handle, frontier, width in GRAPH.findall(log)]
    if not rows:
        raise ValueError("no DFlash2 proposal graph replays were observed")
    previous = None
    # D1 (sm70_swa_hmma_partial) serves both ring states, so it must be the kernel on both sides
    # and one graph may legitimately replay across the boundary.
    hmma = rows[0][0] == "hmma"
    handles = {"short": set(), "full": set()}
    counts = {"short": 0, "full": 0}
    positions = {"short": [], "full": []}
    by_width = {"short": {}, "full": {}}
    for mode, handle, frontier, width in rows:
        if not 2 <= width <= 4:
            raise ValueError(f"unexpected anchor-plus-drafts width {width}")
        if not 1894 <= frontier < 1894 + 300 or (previous is not None and frontier <= previous):
            raise ValueError(f"out-of-order or missing proposal frontier {frontier}")
        context = "short" if frontier < 2048 else "full"
        required = "hmma" if hmma else "short" if fixed_follow else context
        if mode != required:
            raise ValueError(f"the {mode} kernel ran at proposal frontier {frontier}")
        by_width[context].setdefault(str(width), set()).add(handle)
        counts[context] += 1
        positions[context].append(frontier)
        handles[context].add(handle)
        previous = frontier
    if any(counts[k] <= len(handles[k]) for k in handles):
        raise ValueError("the two context ranges did not both replay captured executables")
    shared = handles["short"] & handles["full"]
    if not hmma and bool(shared) != fixed_follow:
        raise ValueError("unexpected graph handle reuse across the context boundary")
    if not fixed_follow:
        for bank in by_width.values():
            if any(len(group) != 1 for group in bank.values()) or len(set.union(*bank.values())) != len(bank):
                raise ValueError("adaptive proposal widths did not use distinct, stable graph handles")
    return dict(kernel="hmma" if hmma else "split", replays=counts, handles={k: sorted(v) for k, v in handles.items()},
                handles_by_width={k: {w:sorted(values) for w, values in bank.items()} for k, bank in by_width.items()},
                last_short=max(positions["short"]), first_full=min(positions["full"]))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--build", type=Path, help="SM70 release build containing apps/ninfer-serve")
    parser.add_argument("--model", type=Path, help="35B artifact with DFlash2")
    parser.add_argument("--evidence", type=Path, default=os.environ.get("EVIDENCE"))
    parser.add_argument("--build-only", action="store_true")
    parser.add_argument("--fixed-follow", action="store_true",
                        help="check that the fixed-policy verification and follow graph retains its original kernel")
    args = parser.parse_args()
    if args.evidence is None or (not args.build_only and not (args.build and args.model)):
        parser.error("supply --evidence or EVIDENCE, plus --build and --model for a GPU check")
    dest = Path(args.evidence).resolve() / ("swa-follow-graph" if args.fixed_follow else "swa-graph-crossing")
    dest.mkdir(parents=True)
    probe = dest / "swa_graph_probe.so"
    toolkit = Path(os.environ.get("CUDA_ROOT", "/usr/local/cuda-12.9"))
    command = [*shlex.split(os.environ.get("CXX", "g++")), "-std=c++17", "-O2", "-shared", "-fPIC",
               "-I" + str(toolkit / "include"), str(HERE / "swa_graph_probe.cpp"), "-o", str(probe),
               "-lcuda", "-ldl"]
    subprocess.run(command, check=True)
    ctypes.CDLL(str(probe))
    measure.save(dest / "probe.json", dict(command=command, sha256=hashlib.sha256(probe.read_bytes()).hexdigest()))
    if args.build_only:
        print(f"Built and loaded {probe}")
        return
    options = SimpleNamespace(patched=args.build, adaptive=not args.fixed_follow, draft_tokens=3,
                              indexed_draft_head=False, dflash35=args.model)
    binary, flags = decode.configure(dest, "35b", "patched", "dflash2", options)
    if "--cuda-graph" not in flags or ("--adaptive-mtp" in flags) == args.fixed_follow:
        raise ValueError("the requested graph or speculation policy was not selected")
    fixture = next(f for f in json.loads((HERE / "shorter-prose-35b.json").read_text())
                   if f["workload"] == "medium-prose")
    previous_preload = os.environ.get("LD_PRELOAD")
    os.environ["LD_PRELOAD"] = str(probe) + (":" + previous_preload if previous_preload else "")
    try:
        with measure.server(binary, flags, dest):
            body = fixture["body"]
            rendered = measure.call("/apply-template", body)["prompt"]
            ids = measure.call("/tokenize", {"model": "bench", "content": rendered, "parse_special": True})["tokens"]
            runs = []
            console = dest / "console.log"
            for index in (1, 2):
                offset = console.stat().st_size
                row = measure.request(dest, "/v1/chat/completions", body, ids=ids, label=f"crossing-{index}")
                if (row["request_sha256"] != fixture["request_sha256"] or row["prompt_tokens"] != 1894 or
                        row["tokens_sha256"] != fixture["donor_tokens_sha256"] or row["output"] != 300 or
                        row["cached"] != 0 or row["computed"] != row["prompt_tokens"]):
                    raise ValueError(f"request {index} did not complete the cold 1894+300 fixture")
                with console.open("rb") as f:
                    f.seek(offset)
                    replay = check_replays(f.read().decode(errors="replace"), args.fixed_follow)
                replay.update(prompt_tokens=row["prompt_tokens"], generated_tokens=row["output"],
                              cached=row["cached"], computed=row["computed"], console_offset=offset)
                runs.append(replay)
    finally:
        if previous_preload is None:
            os.environ.pop("LD_PRELOAD")
        else:
            os.environ["LD_PRELOAD"] = previous_preload
    result, second = runs
    shared = {mode: sorted(set(result["handles"][mode]) & set(second["handles"][mode]))
              for mode in ("short", "full")}
    for mode in ("short", "full"):
        first_widths = result["handles_by_width"][mode]
        second_widths = second["handles_by_width"][mode]
        common = first_widths.keys() & second_widths.keys()
        if not args.fixed_follow and (not common or any(first_widths[w] != second_widths[w] for w in common)):
            raise ValueError(f"cold requests did not reuse the same {mode} graph at each common width")
    if not all(shared.values()):
        raise ValueError("a cold second sequence did not reuse both previously captured graphs")
    result.update(second=second, reused_handles=shared, policy="fixed-follow" if args.fixed_follow else "adaptive")
    measure.save(dest / "crossing.json", result)
    print("PASS", json.dumps(result))


if __name__ == "__main__":
    main()
