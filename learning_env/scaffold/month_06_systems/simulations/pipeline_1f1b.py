"""1F1B pipeline-parallelism simulation (NumPy) — Month 7 system block.

A P-stage pipeline processes M microbatches. This script computes, from (P, M)
alone, the three numbers that matter for interpreting an experiment:

  1. total slot count (wall time) for a GPipe-style schedule: 2*(M+P-1)
  2. bubble ratio = idle slots / total slots = (P-1)/(P+M-1)
  3. peak activations held per worker:  GPipe holds ~M microbatches,
     1F1B holds at most ~P microbatches (the real reason 1F1B exists)

1F1B does NOT reduce the total bubble (same asymptotic as GPipe); it trades a
memory blow-up for a schedule that keeps the pipe full with bounded memory.

For Month-7 (方案第 52 行): if your diagnosis experiment observes a per-step
slowdown that scales with pipeline depth, the bubble is the FIRST system
artifact to rule out — its size is predictable from (P, M) alone.

    python pipeline_1f1b.py
"""


def schedule_math(stages, microbatches):
    P, M = stages, microbatches
    forward_slots = M + P - 1          # pipelined forward wave
    backward_slots = M + P - 1         # backward wave, same shape
    total_slots = forward_slots + backward_slots
    busy = 2 * M * P                   # every stage does M forwards + M backwards
    bubble = 1.0 - busy / (P * total_slots)
    gpipe_peak_acts = M                # store activations of every micro
    f1b_peak_acts = min(M, P) + 1      # at most the pipe depth in flight
    return {
        "total_slots": total_slots,
        "bubble_ratio": bubble,
        "gpipe_peak_activations": gpipe_peak_acts,
        "f1b_peak_activations": f1b_peak_acts,
    }


def main():
    for stages, micros in [(4, 8), (4, 32), (8, 128)]:
        r = schedule_math(stages, micros)
        print(f"stages={stages}  microbatches={micros}")
        print(f"  total slots: {r['total_slots']:4d}   bubble ratio: {r['bubble_ratio']:.3f} "
              f"(ideal (P-1)/(P+M-1) = {(stages - 1) / (stages + micros - 1):.3f})")
        print(f"  peak activations per worker: GPipe ~{r['gpipe_peak_activations']} "
              f"vs 1F1B ~{r['f1b_peak_activations']} (memory win {r['gpipe_peak_activations'] / r['f1b_peak_activations']:.1f}x)")
    print("lesson: the bubble shrinks with more microbatches, and 1F1B keeps")
    print("the same bubble with bounded memory. If your measured per-step time")
    print("does NOT match this arithmetic, look at communication or memory")
    print("before blaming the model mechanism.")


if __name__ == "__main__":
    main()
