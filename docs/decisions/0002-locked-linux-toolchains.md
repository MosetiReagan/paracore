# ADR 0002. Locked Linux build and worker dependencies

Pin the Rust toolchain in `rust-toolchain.toml` and use Cargo's workspace lockfile for the application. Use Python 3.12 and commit uv's lockfile for the worker. Configure PyTorch as the only direct dependency from the explicit PyTorch CPU index. This avoids accidentally pulling GPU-enabled wheels from the default registry. Include both Linux x86-64 and ARM64 in lock resolution and runtime and worker CI.

The PyTorch CPU wheels currently selected for both architectures target glibc 2.28 or newer. Distribution and CPU compatibility also depend on the Rust binary, Python interpreter and remaining wheels. Separate installation checks are required before claiming support for a specific Ubuntu or Debian release or CPU generation.
