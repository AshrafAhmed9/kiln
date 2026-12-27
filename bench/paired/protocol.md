# M5 replication plan, 27 December 2026

Before collecting new data, fix the contrast from the exploratory run at Kiln bd5edcb.
Compare 64 vs 512 prompt tokens per step with a stream running alone as a control.
Predict lower worst gaps but slower first tokens for 64. Keep the original seven-token
prompt, 80-token output, document arrival after token 16, repeated 512-token input and
eight-token output. Run SmolLM2-Instruct 135M then 360M separately on the M5.
One warmup block and ten timed blocks per checkpoint. Shuffle the three conditions
in each block with seed 20261227. Keep all trials. Reject incomplete or changed
greedy token sequences. Measure queue insertion and HTTP client receipt on one clock.

Primary measure is the maximum client gap from token 16 through 80 in each run.
Report paired median differences (64 minus 512), range and direction counts.
Secondary measures are the new request's first token time, remaining time for
the initial response and worst gap at queue insertion. Compare matched timestamps
to distinguish time before enqueue from delivery delay. This is a same-machine
replication with a second model size, not an independent reproduction.
