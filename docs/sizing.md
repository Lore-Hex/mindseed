# Choosing a laptop profile

Use the installed RAM and, when available, a measured free-memory budget.
A sparse model must store **all** experts even if few are used on one token.
A drop in active compute does not make memory bandwidth, routing, cache misses
or the KV cache free. Do not infer benchmark quality from parameter count.

```sh
python3 -I -B mindseed.py size --ram-gib 32 --available-gib 27 --bits 4 --bandwidth-gbps 100 --min-tps 15
python3 -I -B mindseed.py size --ram-gib 32 --tokens 48000000000 --seconds 300 --sustained-pflops 144 --hourly-usd 220.16
```

Omit `--ram-gib` to detect physical RAM on a supported host. `--bandwidth-gbps`
is measured memory bandwidth in decimal GB/s. The planner reserves at least
3 GiB or 30% of RAM for the system, and caps the rest at 80% of optional
available RAM. It assumes 0.65 or 1.12 bytes per total weight for 4/8-bit
estimates, FP16 KV cache at batch one, and 1 GiB of scratch. Actual quantizers,
architectures and operating systems differ. Model fit is for **inference**.
For 30B total, 3B active at 4-bit, the estimate is 19.25 GiB at 1K context
and 22.16 GiB at 32K. The policy rejects the former on a 24 GiB device.
The bandwidth result is a best-case upper bound, not a speed prediction.

Only the 124M and 500M dense profiles have large-model trainer code. The 1B
mix is tested with 124M only. Sparse entries are estimates, not implemented
expert routing, checkpoints, training or GGUF export. No upstream weights
are downloaded or cached on a server.

## Time and price checks

Use 6 x active parameters x training tokens as a rough FLOP proxy, not a
guarantee. Input the whole cluster's measured throughput and price, not one
GPU's. Deduct setup, attestation, loading, export and transfer with
`--overhead` in seconds. Peak compute yields optimistic estimates; attention,
expert imbalance, communication and long contexts can cost substantially more.

- 124M and 1B targets in 300 s need 3.33M targets/s, roughly 2.49 PFLOP/s.
  A faster Mac is useful for testing, but even 10x the measured mixed run
  would take almost five hours. Reopening an owner-generated GGUF is the
  fast path. Do not count server-held shared weights as from-scratch work.
- 30B total / 3B active and 48B targets imply about 864 EFLOP, requiring
  2,880 PFLOP/s sustained in five minutes. [DGX B200](https://www.nvidia.com/en-us/data-center/dgx-b200/)
  and [DGX B300](https://www.nvidia.com/en-us/data-center/dgx-b300/) list 72
  PFLOP/s of **sparse** FP8 per eight GPUs, or 36 dense. MoE routing is not
  hardware 2:4 sparsity. Four nodes at theoretical dense FP8 peak give
  6,000 seconds, eight give 3,000 seconds. At an illustrative $6.88 per GPU
  hour either is about $367 before overhead. No cluster was rented.
- Even assuming a 2,520 PFLOP/s dense FP4 rack, the same estimate gives
  343 seconds at perfect utilization. It is not evidence for a three-minute
  training run. Neither speedups across different precisions nor a fixed
  ratio of tokens to active parameters establish MoE training quality.
- A 64 GB drive holds about 59.6 GiB before filesystem overhead. 48B uint16
  tokens need 96 GB before compression. To fit 185 GB of readable text into
  58 GB requires 3.19:1; this pilot achieved 2.93:1 including metadata.
  Measure a proposed pack before selecting media. A 64 GB drive is not a
  guarantee of 48B unique, rights-cleared tokens.

For larger experiments, benchmark a smaller sparse prototype first. Compare
held-out loss, code, grounded answers and CPU throughput at matched compute.
Measure time to first token with all laptop memory and network costs included.
Keep private notes local or behind independently verified confidential execution.
