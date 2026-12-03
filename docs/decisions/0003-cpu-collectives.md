# ADR 0003. Gloo CPU collectives

Use the TCP Gloo backend included in the locked CPU PyTorch build. Rust admits ranks using host CPU profiles and manages their lifecycle. Each rank streams disjoint data and participates in a token-weighted gradient reduction. Rank zero publishes the global model and optimizer state, along with RNG state for all ranks.

The control plane uses local processes or operator-configured SSH with verified host keys. The Gloo data plane requires a private network. Rank processes need identical prepared datasets and access to compatible checkpoint artifacts. Recovery preserves rank count and numerical configuration.

Source build information on the available x86-64 VM reported Gloo, oneDNN, MKL and OpenMP. MPI was unavailable in that build. CPU backend and instruction availability depend on the locked wheel and host.
