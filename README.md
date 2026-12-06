# gpu-ptm-burnin

Heat/cool cycles for a **phase-change thermal pad (PTM)** on NVIDIA GPUs, after a repaste.

Phase-change pads, such as Thermal Grizzly PhaseSheet PTM or Honeywell PTM7950, change phase at
about 45 °C. They fill the gaps fully only after a few heat cycles. Gaming covers this sooner or later, but this
script does it in under an hour, under watch, with a safety stop.

> Not affiliated with Thermal Grizzly, Honeywell or NVIDIA. Use at your own risk.

## What one cycle does

1. **Heat:** full GPU load (fp16 matrix multiply on CUDA) until one of these comes first:
   - the GPU reaches `--hot` (75 °C);
   - the temperature plateaus (at least `--plateau-min` 62 °C and less than 1 °C rise in `--plateau-s` 90 s),
     for example when the fan curve holds it there;
   - `--heat-max` (8 min) passes.
2. **Cool:** no load until the GPU drops to `--cool` (45 °C) or `--cool-max` (8 min) passes.

The default is 10 cycles. Done cycles are saved to `ptm_burnin_state.json`, so a rerun continues where it
stopped. At `--abort` (87 °C) the load stops at once. Every reading goes to `ptm_burnin_log.csv`
(time, GPU, cycle, phase, °C, W, fan %).

## Requirements

- An NVIDIA GPU, a driver with `nvidia-smi` on PATH.
- Python 3.9+ and PyTorch with CUDA (`pip install torch --index-url https://download.pytorch.org/whl/cu128`
  or any CUDA build that matches your driver).
- No admin rights. Windows and Linux.

## Usage

```
python ptm_burnin.py                     # list GPUs (index, name, PCI subsystem) and exit
python ptm_burnin.py --gpu 0             # cycles on GPU 0, up to --cycles (10)
python ptm_burnin.py --gpu 0,1           # two GPUs at the same time
python ptm_burnin.py --vendor 19DA       # every GPU whose PCI subsystem vendor is 19DA (Zotac)
python ptm_burnin.py --gpu 0 --more 3    # 3 more cycles, whatever the state says
python ptm_burnin.py --reset             # clear the state (0 cycles done)
python ptm_burnin.py --help              # all thresholds
```

GPU indexes are the same as in `nvidia-smi` (the script sets `CUDA_DEVICE_ORDER=PCI_BUS_ID`). Picking the
card by subsystem vendor helps in a multi-GPU box where only one card got the PTM.

Common subsystem vendor IDs: `19DA` Zotac, `1462` MSI, `1043` ASUS, `3842` EVGA, `1458` Gigabyte,
`10DE` NVIDIA (Founders Edition).

`run.bat` is a Windows shortcut that passes its arguments through.

## Example: Zotac RTX 3090, 2026-12-03

10 cycles after a repaste with Thermal Grizzly PhaseSheet PTM, next to a second RTX 3090 that was idle. The
first run stopped after cycle 1 and continued 3.5 h later (the pause is cut out of the plot).

![Zotac RTX 3090, 10 cycles](examples/zotac-rtx3090-2026-12-03.png)

Console output of the second run:

```
GPU0 cycle 2/10: heat 5.0 min to 62 C (plateau), cool 0.3 min to 45 C
GPU0 cycle 3/10: heat 2.5 min to 63 C (plateau), cool 0.3 min to 45 C
GPU0 cycle 4/10: heat 2.5 min to 75 C (75 C), cool 2.1 min to 45 C
GPU0 cycle 5/10: heat 1.1 min to 75 C (75 C), cool 2.1 min to 45 C
...
GPU0 cycle 10/10: heat 0.9 min to 75 C (75 C), cool 3.5 min to 45 C
```

The first cycles plateaued at about 62 °C, where the fan control held the card at its target temperature;
the later cycles reached 75 °C. Console messages are translated from the original Lithuanian run. Raw log: [examples/zotac-rtx3090-2026-12-03.csv](examples/zotac-rtx3090-2026-12-03.csv).

## Notes

- If your fan curve keeps the card below `--hot`, the plateau rule ends the heat phase instead. For a real
  melt the pad should get well above its phase-change point, so a fixed low fan speed during the run helps.
- Laptop GPUs and cards with a shared heatsink also heat the CPU or the neighbour card. Watch them too.
- The script only reads sensors through `nvidia-smi` and runs a matmul load; it does not change clocks,
  power limits or fan settings.

## License

MIT, see [LICENSE](LICENSE).
