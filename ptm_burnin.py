# -*- coding: utf-8 -*-
"""
ptm_burnin.py - heat/cool cycles for a phase-change thermal pad (PTM) on NVIDIA GPUs.

Phase-change pads (for example Thermal Grizzly PhaseSheet PTM or Honeywell PTM7950) only melt
fully and settle into the gaps after a few heat cycles. This script does those cycles for you:

  1. HEAT: full GPU load (fp16 matmul) until one of these happens:
       - the temperature reaches --hot (default 75 C), or
       - the temperature plateaus (>= --plateau-min C and rose < 1 C in the last --plateau-s s),
         for example because the fan curve holds it there, or
       - --heat-max minutes pass.
  2. COOL: no load until the temperature drops to --cool (default 45 C) or --cool-max minutes pass.

Done cycles are saved to ptm_burnin_state.json, so a rerun continues where it stopped.
Safety: at --abort C (default 87) the load stops at once and the run ends.
Log: ptm_burnin_log.csv (time, gpu, cycle, phase, C, W, fan %).

Usage (no admin rights needed; Ctrl+C stops):
  python ptm_burnin.py                    list GPUs and exit
  python ptm_burnin.py --gpu 0            cycles on GPU 0 (nvidia-smi index) up to --cycles (10)
  python ptm_burnin.py --vendor 19DA      cycles on every GPU whose PCI subsystem vendor is 19DA (Zotac)
  python ptm_burnin.py --gpu 0 --more 3   3 more cycles, whatever the state says
  python ptm_burnin.py --reset            clear the state (0 cycles done)

Not affiliated with Thermal Grizzly, Honeywell or NVIDIA.
"""
import argparse
import csv
import json
import os
import subprocess
import sys
import threading
import time

os.environ["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"      # CUDA indexes = nvidia-smi indexes

HERE = os.path.dirname(os.path.abspath(__file__))
LOG = os.path.join(HERE, "ptm_burnin_log.csv")
STATE = os.path.join(HERE, "ptm_burnin_state.json")
lock = threading.Lock()


def read(i):
    """(temp C, watts, fan %) of GPU i from nvidia-smi; (None, None, '?') if it fails."""
    o = subprocess.run(["nvidia-smi", "-i", str(i), "--query-gpu=temperature.gpu,power.draw,fan.speed",
                        "--format=csv,noheader,nounits"], capture_output=True, text=True).stdout.strip()
    try:
        t, w, f = (x.strip() for x in o.split(","))
        return int(float(t)), float(w), f
    except Exception:
        return None, None, "?"


def log(row):
    with lock:
        new = not os.path.exists(LOG)
        with open(LOG, "a", newline="", encoding="utf-8") as fh:
            wr = csv.writer(fh)
            if new:
                wr.writerow(["time", "gpu", "cycle", "phase", "temp_c", "watts", "fan_pct"])
            wr.writerow(row)


def load_done():
    try:
        with open(STATE, encoding="utf-8") as fh:
            return int(json.load(fh).get("done", 0))
    except Exception:
        return 0


def save_done(n, total):
    with lock:
        with open(STATE, "w", encoding="utf-8") as fh:
            json.dump({"done": n, "total": total, "updated": time.strftime("%Y-%m-%d %H:%M:%S")}, fh, indent=1)


def list_gpus():
    """[(index, name, subsystem id)] from nvidia-smi."""
    o = subprocess.run(["nvidia-smi", "--query-gpu=index,name,pci.sub_device_id", "--format=csv,noheader"],
                       capture_output=True, text=True).stdout.strip().splitlines()
    out = []
    for line in o:
        idx, name, sub = (x.strip() for x in line.split(","))
        out.append((int(idx), name, sub))
    return out


def worker(i, torch, stop, first, last, a_):
    dev = f"cuda:{i}"
    a = torch.randn(8192, 8192, device=dev, dtype=torch.float16)
    b = torch.randn_like(a)
    for cyc in range(first, last + 1):
        # HEAT
        t0 = time.time(); peak = 0; hist = []; last_log = 0; why = "time limit"
        while not stop.is_set():
            for _ in range(20):
                a @ b
            torch.cuda.synchronize(dev)
            temp, w, fan = read(i)
            if temp is None:
                continue
            now = time.time(); peak = max(peak, temp); hist.append((now, temp))
            if now - last_log >= 5:
                log([time.strftime("%H:%M:%S"), i, cyc, "heat", temp, w, fan]); last_log = now
            if temp >= a_.abort:
                print(f"GPU{i}: {temp} C >= {a_.abort} - SAFETY STOP, load stopped!", flush=True)
                stop.set(); return
            if temp >= a_.hot:
                why = f"{a_.hot} C"; break
            old = [t for ts, t in hist if now - ts >= a_.plateau_s]
            if temp >= a_.plateau_min and old and temp - old[-1] < 1:
                why = "plateau"; break
            if now - t0 > a_.heat_max * 60:
                break
        heat_s = time.time() - t0
        # COOL
        t1 = time.time()
        while not stop.is_set():
            time.sleep(3)
            temp, w, fan = read(i)
            if temp is not None:
                log([time.strftime("%H:%M:%S"), i, cyc, "cool", temp, w, fan])
            if (temp is not None and temp <= a_.cool) or time.time() - t1 > a_.cool_max * 60:
                break
        if stop.is_set():
            return
        save_done(cyc, last)
        print(f"GPU{i} cycle {cyc}/{last}: heat {heat_s / 60:.1f} min to {peak} C ({why}), "
              f"cool {(time.time() - t1) / 60:.1f} min to {read(i)[0]} C", flush=True)
    print(f"GPU{i}: cycles done ({last}/{last}).", flush=True)


def main():
    p = argparse.ArgumentParser(description="Heat/cool cycles for a phase-change thermal pad (PTM) on NVIDIA GPUs.")
    sel = p.add_mutually_exclusive_group()
    sel.add_argument("--gpu", help="nvidia-smi index(es), comma-separated, e.g. 0 or 0,1")
    sel.add_argument("--vendor", help="PCI subsystem vendor ID, e.g. 19DA (Zotac), 1462 (MSI), 1043 (ASUS)")
    p.add_argument("--cycles", type=int, default=10, help="total cycles (default 10)")
    p.add_argument("--more", type=int, help="run this many more cycles, whatever the state says")
    p.add_argument("--reset", action="store_true", help="clear the state (0 cycles done) and exit")
    p.add_argument("--hot", type=int, default=75, help="heat until this C (default 75)")
    p.add_argument("--cool", type=int, default=45, help="cool until this C (default 45)")
    p.add_argument("--abort", type=int, default=87, help="safety stop at this C (default 87)")
    p.add_argument("--plateau-min", type=int, default=62, help="plateau counts only from this C (default 62)")
    p.add_argument("--plateau-s", type=int, default=90, help="plateau window in seconds (default 90)")
    p.add_argument("--heat-max", type=float, default=8, help="max heat minutes per cycle (default 8)")
    p.add_argument("--cool-max", type=float, default=8, help="max cool minutes per cycle (default 8)")
    a = p.parse_args()

    if a.reset:
        save_done(0, a.cycles); print("State cleared: 0 cycles done."); return 0
    if not (a.cool < a.hot < a.abort):
        print("Need --cool < --hot < --abort."); return 2

    gpus = list_gpus()
    if not gpus:
        print("nvidia-smi found no GPUs."); return 1
    if a.gpu:
        want = {int(x) for x in a.gpu.split(",") if x.strip()}
        idx = [g[0] for g in gpus if g[0] in want]
    elif a.vendor:
        v = a.vendor.upper().removeprefix("0X")
        idx = [g[0] for g in gpus if g[2].upper().endswith(v)]
    else:
        idx = []
    print("GPUs:")
    for g in gpus:
        print(f"  GPU{g[0]} {g[1]} subsystem {g[2]} {'<- selected' if g[0] in idx else ''}")
    if not idx:
        print("\nNo GPU selected. Pick one with --gpu N or --vendor ID (see --help)."); return 1

    done = load_done()
    first, last = (done + 1, done + a.more) if a.more else (done + 1, a.cycles)
    if first > last:
        print(f"All {a.cycles} cycles already done ({STATE}). Start over: --reset"); return 0

    import torch
    if not torch.cuda.is_available():
        print("CUDA not available in this PyTorch."); return 1
    print(f"\nCycles on: " + ", ".join(f"GPU{i}" for i in idx) + f". Done {done}, now cycles {first}..{last}.")
    print(f"Heat to {a.hot} C or until it plateaus (>= {a.plateau_min} C, < 1 C in {a.plateau_s} s), "
          f"max {a.heat_max:g} min; cool to {a.cool} C (max {a.cool_max:g} min). Safety stop {a.abort} C. "
          f"Ctrl+C stops.\n", flush=True)
    stop = threading.Event()
    ts = [threading.Thread(target=worker, args=(i, torch, stop, first, last, a), daemon=True) for i in idx]
    for t in ts:
        t.start()
    try:
        while any(t.is_alive() for t in ts):
            time.sleep(1)
    except KeyboardInterrupt:
        stop.set(); print("Stopped.")
    print(f"\nCycles done: {load_done()}. Log: {LOG}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
