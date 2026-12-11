#!/usr/bin/env python3
"""Cold prefill, cache, numerical and service measurements inside qualification/window.py."""
import argparse
from contextlib import contextmanager
import gzip
import hashlib
import json
import os
import re
from pathlib import Path
import shlex
import shutil
import subprocess as sp
import time
from urllib.error import HTTPError
from urllib.request import Request, urlopen

HERE = Path(__file__).resolve().parent
MODELS = Path("/models/ninfer")
Q4 = MODELS / "qwen4-35b-a3b-wavecut"
WEIGHTS = {"27b": MODELS / "qwen3_8_27b_nvfp4.v3.ninfer",
           "35b": Q4 / "Qwen4-35B-A3B-NVFP4-Abliterated-ninfer-v3.ninfer"}
TABLE = Q4 / "Qwen4-35B-A3B-ngram-table-BF16-ninfer-v3.ninfer"
TABLE_RESIDENCY = "disk"
VOLTA = Path("/models/engine/drcain1-ninfer-volta")
ARCHIVE = Path("/models/ninfer-all/archive/2026-12-08.2+d1fb3d1/llama-swap.yaml")
PORT = 18179
LIMIT = 40960
CHUNK = 2048
FIX = json.loads(gzip.decompress((HERE/"prompts.json.gz").read_bytes()))
BASE = "http://127.0.0.1:" + str(PORT)
BASE_OPS = ("gated_delta_net_two_stage","sparse_attention","softmax_attention","linear_nvfp4_a16",
            "gdn_input_proj","gdn_input_proj_conv_snapshot","hyper_connection")
OPS = (*BASE_OPS,
       "linear_volta_nvfp4_qpn","linear_swiglu_nvfp4","linear_q4_a16","linear_q8_a16","linear_bf16_a16",
       "linear_volta_fp8_qpn","linear_fp8_a16","linear_topk","linear_dynamic_grouped_conv_add",
       "context_kv_materialize","sliding_window_attention","attn_input_proj","linear_swiglu_q8_a16")


def save(path, value):
    path.write_text(json.dumps(value,indent=2,allow_nan=False)+"\n")


def call(path, body=None, timeout=240):
    data = json.dumps(body).encode() if body is not None else None
    req = Request(BASE+path,data=data,headers={"Content-Type":"application/json"})
    try:
        with urlopen(req,timeout=timeout) as response:
            return json.load(response)
    except HTTPError as e:
        raise RuntimeError(f"{path} returned {e.code}: {e.read().decode()[:1000]}") from e


def bench_args(model, arm, folder, cache):
    donor = arm == "volta"
    weights = WEIGHTS[model] if not donor else VOLTA/"artifacts/qwen3_8_27b_nvfp4.volta.ninfer"
    args = [str(weights),"--model-id","bench","--host","127.0.0.1","--port",str(PORT),
            "--max-context",str(LIMIT),"--max-concurrency","1","--prefill-chunk",str(CHUNK),
            "--spec","none","--cuda-graph","--kv-dtype","int8" if model == "27b" else "fp8",
            "--request-log-jsonl",str(folder/"requests.jsonl")]
    if donor:
        return args + ["--linear-state-dtype","fp32","--no-prefix-reuse","--host-cache-capacity","0B",
                       "--context-capacity","auto","--gpu-timing","--no-vision"]
    shutil.copyfile(HERE/"pg500.json",folder/"profile.json")
    args += ["--device-profile-path",str(folder/"profile.json"),"--kv-capacity",str(LIMIT)]
    if model == "35b":
        args += ["--ngram-table",str(TABLE),"--ngram-residency",TABLE_RESIDENCY,
                 "--kv-resident","8192" if cache else "all"]
    if not cache:
        return args + ["--no-prefix-reuse"]
    args += ["--log-stats-interval-ms","500","--host-cache-mib","auto","--host-cache-reserve-mib","4096"]
    if model == "27b":
        # A small device tier makes the pressure/restore test finish in a few requests.
        args += ["--use-alt-prefix-caching","--device-snapshot-slots","1"]
        for flag in ("--kv-capacity","--max-context"):
            args[args.index(flag)+1] = "12288"
    return args


def archived_args(key, folder):
    import yaml
    config = yaml.safe_load(ARCHIVE.read_text())
    cmd = config["models"][key]["cmd"].replace("${PORT}",str(PORT))
    for k,v in config["macros"].items(): cmd = cmd.replace("${"+k+"}",v)
    args = shlex.split(cmd)[1:]
    for flag, value in (("--request-log-jsonl",str(folder/"requests.jsonl")),("--model-id","bench")):
        args[args.index(flag)+1] = value
    if "--device-profile-path" in args:
        i = args.index("--device-profile-path")+1
        shutil.copyfile(args[i],folder/"profile.json")
        args[i] = str(folder/"profile.json")
    return args


@contextmanager
def server(binary, args, folder, profile=False, trace_graph_nodes=False):
    session = f"VoltaPrefill{os.getpid()}x{time.monotonic_ns()}"
    argv = [str(binary),*args]
    save(folder/"argv.json",argv)
    env = os.environ.copy()
    if "--no-prefix-reuse" in args:
        # The dense INT8 planner otherwise adjusts the requested 2048 by up to 256.
        env["NINFER_PREFILL_ALIGN"]="0"
        save(folder/"environment.json",{"NINFER_PREFILL_ALIGN":"0"})
    profile_args = ["nsys","launch","--session-new="+session,"--trace=cuda",
                    "--cuda-event-trace=false","--wait=all"] if profile else []
    if profile and trace_graph_nodes:
        profile_args.append("--cuda-graph-trace=node")
    marker = folder/"nsys-session.json"
    if profile: save(marker,session)
    with (folder/"console.log").open("w") as log:
        proc = sp.Popen(profile_args+argv,stdout=log,stderr=sp.STDOUT,env=env)
        try:
            for i in range(420):
                if proc.poll() not in (None,0) or (not profile and proc.poll() is not None):
                    raise RuntimeError(f"Server exited {proc.returncode}: {folder/'console.log'}")
                try:
                    call("/health",timeout=2)
                    break
                except (ValueError,RuntimeError,OSError):
                    time.sleep(1)
            else:
                raise RuntimeError(f"Server startup timed out: {folder/'console.log'}")
            yield session
        finally:
            if profile:
                stopped=sp.run(["nsys","shutdown","--session="+session,"--kill=sigterm"],
                               stdout=log,stderr=log,timeout=60)
                if stopped.returncode==0: marker.unlink(missing_ok=True)
            if proc.poll() is None:
                proc.terminate()
            try:
                proc.wait(timeout=30)
            except sp.TimeoutExpired:
                proc.kill()
                proc.wait()
            if profile:
                for _ in range(90):
                    pids = sp.check_output(["nvidia-smi","--query-compute-apps=pid",
                                            "--format=csv,noheader"],text=True)
                    if not pids.strip(): break
                    time.sleep(1)


def fixture(model, depth, block, donor=False):
    sample = next(s for s in FIX if s["depth"]==depth and s["block"]==block)
    body = {**sample["prose"],"model":"bench","max_tokens":32}
    body.pop("ignore_eos",None)
    if donor:
        return "/v1/chat/completions",body,None
    prompt = call("/apply-template",body)["prompt"]
    ids = call("/tokenize",{"model":"bench","content":prompt,"parse_special":True})["tokens"]
    # The donor accepts chat only. Preserve the wire request when both frontends agree,
    # and otherwise submit the donor's exact token sequence to both target servers.
    if model=="27b":
        donor_ids=json.loads(gzip.decompress((HERE/"donor-27b-ids.json.gz").read_bytes()))[FIX.index(sample)]
        if len(donor_ids)!=depth: raise ValueError("Donor fixture depth mismatch")
        if ids==donor_ids: return "/v1/chat/completions",body,ids
        ids=donor_ids
    if len(ids)<depth:
        # Extend the body of the raw prompt while keeping the same terminal instruction.
        ids = ids[:16] + [ids[16]]*(depth-len(ids)) + ids[16:]
    elif len(ids)>depth:
        ids = ids[:16] + ids[16+len(ids)-depth:]
    return "/v1/completions", {"model":"bench","prompt":ids,"max_tokens":32,"temperature":0,
                               "stream":True,"seed":body["seed"]},ids


def request(folder,endpoint,body,ids=None,label="request",*,timeout=600):
    path = folder/"requests.jsonl"
    start = path.stat().st_size if path.exists() else 0
    data=json.dumps(body,sort_keys=True,separators=(",",":")).encode()
    sample = folder/f"{label}-vram.csv"
    with sample.open("w") as out:
        sampler = sp.Popen(["nvidia-smi","--query-gpu=memory.used","--format=csv,noheader,nounits",
                            "-lms","100"],stdout=out,stderr=sp.DEVNULL)
        try:
            req = Request(BASE+endpoint,data=data,headers={"Content-Type":"application/json"})
            first=None
            pieces=[]
            t0=time.monotonic()
            with urlopen(req,timeout=timeout) as stream:
                for raw in stream:
                    if not raw.startswith(b"data:") or raw[5:].strip()==b"[DONE]": continue
                    event=json.loads(raw[5:])
                    if event.get("error"): raise RuntimeError(event["error"])
                    choices = event.get("choices", [])
                    if event.get("type") == "content_block_delta" and event["delta"]["type"] == "text_delta":
                        choices = [{"text": event["delta"]["text"]}]
                    for choice in choices:
                        delta = choice.get("delta",{})
                        piece = choice.get("text") or delta.get("content") or delta.get("reasoning_content")
                        if piece:
                            pieces.append(piece)
                            if first is None: first=time.monotonic()-t0
            wall=time.monotonic()-t0
        finally:
            sampler.terminate()
            sampler.wait()
    for _ in range(60):
        with path.open("rb") as f:
            f.seek(start)
            events=[json.loads(line) for line in f if line.endswith(b"\n")]
        done=next((r for r in events if r.get("event") in ("request_done","request_error")),None)
        if done: break
        time.sleep(.1)
    if not done or done["event"]!="request_done" or first is None:
        raise RuntimeError(f"No completed generation at {folder}")
    r,t=done["result"],done["timings_seconds"]
    vram=[int(s) for s in sample.read_text().splitlines() if s.strip().isdigit()]
    if not vram or r["completion_tokens"]<1: raise RuntimeError("Missing VRAM or output")
    return dict(request_sha256=hashlib.sha256(data).hexdigest(),
                tokens_sha256=hashlib.sha256(json.dumps(ids,separators=(",",":")).encode()).hexdigest() if ids else None,
                prompt_tokens=r["prompt_tokens"],cached=r["prefix_cache_hit_tokens"],
                computed=r["computed_prefill_tokens"],output=r["completion_tokens"],
                prefill_tps=r["computed_prefill_tokens"]/t["prefill"] if t["prefill"] else 0,
                ttft_s=first,engine_ttft_s=t.get("ttft"),decode_tps=(r["completion_tokens"]-1)/t["decode"]
                if t["decode"] else None,wall_s=wall,peak_vram_mib=max(vram),path=r.get("prefix_reuse_path"),
                text="".join(pieces),generated_ids=r.get("generated_token_ids"))


def measure_speed(model,arm,binary,round_,root,profile=False):
    folder=root/f"{model}-{arm}-{round_}"
    folder.mkdir()
    args=bench_args(model,arm,folder,False)
    donor=arm=="volta"
    with server(binary,args,folder,profile=profile) as session:
        for depth in ([8192] if profile else [8192,32768]):
            endpoint,body,ids=fixture(model,depth,(round_-1)%2+1,donor)
            if profile:
                body["max_tokens"]=1
                sp.run(["nsys","start","--session="+session,"--sample=none","--cpuctxsw=none",
                        "--output="+str(folder/"prefill")],check=True,timeout=60)
            try:
                row=request(folder,endpoint,body,ids,label=str(depth))
            finally:
                if profile:
                    sp.run(["nsys","stop","--session="+session],check=True,timeout=180)
            if donor:
                fingerprints=json.loads((HERE/"donor-27b-tokens.json").read_text())
                proof=next(f for f in fingerprints if f["depth"]==depth and f["block"]==(round_-1)%2+1)
                if proof["length"]!=row["prompt_tokens"]: raise ValueError("Donor token depth changed")
                row["tokens_sha256"]=proof["sha256"]
            row.update(arm=arm,model=model,round=round_,depth=depth,endpoint=endpoint,
                       table=str(TABLE) if model=="35b" else None,table_residency=TABLE_RESIDENCY if model=="35b" else None)
            save(folder/f"{depth}.json",row)
            if row["prompt_tokens"]!=depth or row["cached"]!=0 or row["computed"]!=depth:
                raise ValueError(f"Cold request mismatch {row}")
    if profile:
        with (folder/"kernel-summary.csv").open("w") as out:
            sp.run(["nsys","stats","--report","cuda_gpu_kern_sum","--format","csv",
                    str(folder/"prefill.nsys-rep")],stdout=out,check=True,timeout=180)


def quality(model,arm,binary,root):
    folder=root/f"{model}-quality-{arm}"
    folder.mkdir()
    # One disjoint document with at least 8192 tokens. Capture selected full-vocabulary rows.
    content=next(s for s in FIX if s["depth"]==32768)["prose"]["messages"][0]["content"]
    corpus=folder/"text.txt"
    corpus.write_text(content[:65000])
    args=[str(binary),str(WEIGHTS[model]),"--text",str(corpus),"--context","8192","--disjoint",
          "--kv-dtype","int8" if model=="27b" else "fp8","--output",str(folder/"report")]
    if model=="35b": args+=["--ngram-table",str(TABLE),"--ngram-residency",TABLE_RESIDENCY,"--kv-resident","all"]
    shutil.copyfile(HERE/"pg500.json", folder/"profile.json")
    save(folder/"argv.json",args)
    with (folder/"console.log").open("w") as log:
        sp.run(args,stdout=log,stderr=sp.STDOUT,check=True,
               env={**os.environ, "NINFER_DEVICE_PROFILES": str(folder/"profile.json"),
                    "NINFER_PREFILL_ALIGN":"0", "QUALIFICATION_TARGETS":str(folder/"targets.bin"),
                    "QUALIFICATION_LOGITS":str(folder/"logits.bin")})
    log = (folder/"console.log").read_text()
    widths = [int(n) for n in re.findall(r"^QUAL_FORWARD (\d+)$", log, re.M)]
    tiles = [int(n) for n in re.findall(r"^QUAL_HEAD (\d+)$", log, re.M)]
    if widths != [CHUNK]*3 + [CHUNK-1] or sum(tiles) != 8191 or (model == "35b" and max(tiles)>512):
        raise ValueError(f"Unexpected scoring geometry: {widths=} {tiles=}")
    targets = (folder/"targets.bin").read_bytes()
    if len(targets) != 8191 * 4:
        raise ValueError("Incomplete target token capture")
    report_path, = folder.rglob("report.json")
    report = json.loads(report_path.read_text())
    report["execution"].update(forward_widths=widths, score_tile_widths=tiles,
                               score_tile_tokens=max(tiles), targets_sha256=hashlib.sha256(targets).hexdigest(),
                               profile_sha256=hashlib.sha256((folder/"profile.json").read_bytes()).hexdigest())
    save(report_path, report)


def smoke(key,binary,root):
    folder=root/("smoke-"+key.split("/")[-1])
    folder.mkdir()
    with server(binary,archived_args(key,folder),folder):
        ans=call("/v1/chat/completions",{"model":"bench","messages":[{"role":"user","content":"Say READY."}],
                                        "temperature":0,"max_tokens":16,"reasoning_effort":"none"})
        if not ans["choices"][0]["message"]["content"].strip(): raise ValueError("Empty smoke response")
        save(folder/"response.json",ans)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--mode",choices=["speed","profile","quality","cache","smoke","tests","memcheck"],required=True)
    p.add_argument("--stock",type=Path,required=True,help="stock build directory")
    p.add_argument("--patched",type=Path,required=True,help="verified patched build directory")
    p.add_argument("--models",nargs="+",choices=["27b","35b"],default=["27b","35b"])
    p.add_argument("--rounds",default=3,type=int)
    p.add_argument("--ops",nargs="+",choices=OPS)
    p.add_argument("--arms",nargs="+",choices=["stock","patched","volta"],
                   default=["stock","patched","volta"],help="arms to run for profiling, scoring or speed")
    args=p.parse_args()
    root=Path(os.environ["EVIDENCE"]).resolve()/args.mode
    root.mkdir(exist_ok=True)
    bins={"stock":args.stock.resolve(),"patched":args.patched.resolve()}
    if args.mode == "memcheck":
        binary = bins["patched"]/"qualification/ninfer_sparse_attention_test"
        with (root/"memcheck.log").open("w") as log:
            sp.run(["compute-sanitizer", "--tool", "memcheck", "--error-exitcode", "1", binary],
                   env={**os.environ, "NINFER_TEST_VOLTA_ALIGNMENT":"1"},
                   stdout=log, stderr=sp.STDOUT, check=True)
        return
    if args.mode=="tests":
        failed = []
        test_dir = bins["patched"]/"qualification"
        manifest = test_dir/"operation-tests.json"
        if args.ops:
            names = [f"ninfer_{op}_test" for op in args.ops]
        elif manifest.is_file():
            names = json.loads(manifest.read_text())
        else:
            names = [f"ninfer_{op}_test" for op in OPS
                     if op in BASE_OPS or (test_dir/f"ninfer_{op}_test").is_file()]
        if not names or not set(names) <= {f"ninfer_{op}_test" for op in OPS}:
            raise ValueError(f"Unexpected operation test list in {manifest}")
        for name in names:
            exe=test_dir/name
            extra=["--int8-prompt-only"] if "softmax_attention" in exe.name else []
            with (root/(exe.name+".log")).open("w") as log:
                status = sp.run([str(exe),*extra],stdout=log,stderr=sp.STDOUT).returncode
                if status: failed.append((name,status))
        if failed: raise RuntimeError(f"Operation tests failed: {failed}")
        return
    if args.mode=="smoke":
        for key in ("ninfer-all/qwen3.8-27b-hybrid","qwen4-35b-a3b-q4-1m"):
            smoke(key,bins["patched"]/"apps/ninfer-serve",root)
        return
    for model in args.models:
        if args.mode=="cache":
            from cache_checks import check
            check(model,bins["patched"]/"apps/ninfer-serve",root)
        elif args.mode=="quality":
            for arm,build in bins.items():
                if arm in args.arms: quality(model,arm,build/"qualification/score",root)
        else:
            for r in range(1,(args.rounds if args.mode=="speed" else 1)+1):
                for arm in (["stock","patched"] if r%2 else ["patched","stock"]):
                    if arm not in args.arms: continue
                    measure_speed(model,arm,bins[arm]/"apps/ninfer-serve",r,root,args.mode=="profile")
                if model=="27b" and args.mode=="speed" and "volta" in args.arms:
                    measure_speed(model,"volta",VOLTA/"runtime/ccad49b-no-k8v4/ninfer-serve-run",r,root)


if __name__=="__main__":
    main()
