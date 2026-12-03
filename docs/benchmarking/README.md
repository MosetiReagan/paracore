# Benchmarking

- [Reproduce the CLI benchmark](../testing/README.md#measurements)
- [Ubuntu x86-64, four vCPUs with native and 8 GiB-capped runs](ubuntu-24.04-x86_64-smoke.md)
- [Ubuntu x86-64, repeated four-vCPU/8 GiB and eight-vCPU/16 GiB scopes](ubuntu-24.04-x86_64-8vcpu-16g.md)
- [Gloo scaling on one VM](distributed.md)
- [Gloo failure recovery and scaling across two VMs](two-vm-gloo.md)

Pass `--with-evaluation --with-inference --repeats 3` to the CLI benchmark to include held-out evaluation and deterministic greedy generation on each trained model. Each sample records the dataset fingerprint and tokenizer SHA-256; the configuration records the generated source corpus SHA-256. Inference reports end-to-end tokens/s including worker startup and model loading, plus the worker's generation-loop time and tokens/s. Generated token IDs and early EOS termination are retained, so a shorter completion is visible. These synthetic workload measurements do not establish general model quality or capacity.
