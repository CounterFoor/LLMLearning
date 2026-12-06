"""ZeRO/FSDP sharding memory arithmetic (NumPy) — Month 7 system block.

Computes the per-worker memory profile for optimizer state, gradients and
parameters under three strategies:
  * DDP           — every worker holds a FULL copy of everything
  * ZeRO-1        — optimizer states sharded (all-gather at update)
  * ZeRO-3/FSDP   — parameters, gradients AND optimizer states all sharded;
                    params are all-gathered per micro-batch, freed after use

The numbers are bytes-per-worker for a model with `params` parameters,
`workers` workers, float32 params/grads, float32+float32 Adam moments.

For Month-7 (方案第 52 行): if your diagnosis experiment is limited by memory
on one GPU, the confound is "sharding changes which batches/seq-lens you can
run" — which changes the TRAINING DYNAMICS you observe, not the mechanism.

    python zero_fsdp.py
"""


def profile(params, workers):
    """Returns dict strategy -> {param, grad, opt, total} bytes per worker."""
    fp32 = 4
    adam = 2 * fp32  # m + v
    full_param = params * fp32
    full_grad = params * fp32
    full_opt = params * adam

    ddp = {"param": full_param, "grad": full_grad, "opt": full_opt}
    ddp["total"] = ddp["param"] + ddp["grad"] + ddp["opt"]

    z1 = {"param": full_param, "grad": full_grad, "opt": full_opt / workers}
    z1["total"] = z1["param"] + z1["grad"] + z1["opt"]

    # ZeRO-3: params, grads and opt states sharded; each micro-batch all-gathers
    # the needed param shard (counted once as a steady-state working buffer)
    z3 = {"param": full_param / workers, "grad": full_grad / workers,
          "opt": full_opt / workers, "gather_buf": full_param / workers}
    z3["total"] = sum(z3.values())
    return {"ddp": ddp, "zero1": z1, "zero3_fsdp": z3}


def main():
    workers = 8
    for params, label in [(7e9, "7B model"), (1.3e9, "1.3B model")]:
        prof = profile(params, workers)
        print(f"{label} ({params/1e9:.1f}B params, {workers} workers), bytes/worker:")
        for name, p in prof.items():
            print(f"  {name:12s} total {p['total']/2**30:6.2f} GiB")
    print("lesson: ZeRO-3 removes the per-worker full-copy cost but ADDS an")
    print("all-gather on the critical path every micro-batch. Memory savings")
    print("and communication cost trade off -- both are system artifacts that")
    print("can leak into your measured training dynamics.")


if __name__ == "__main__":
    main()
