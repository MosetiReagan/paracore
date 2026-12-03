"""Generate the canonical finding ledger and counts from the independent audit."""
import json
from pathlib import Path
import re

root = Path(__file__).resolve().parents[1]
rows = []


def add(id_, feature, source, method, result, evidence, status="PASS", severity="", closure=""):
    rows.append(dict(id=id_, feature=feature, source=source, method=method, result=result,
                     evidence=evidence, status=status, severity=severity, closure=closure))


add("A01", "Clean build and Rust–Python–React ownership", "Cargo.toml; crates/local-ai/src/{api,worker,distributed}.rs; python/local_ai_worker/__main__.py; dashboard/src/api.ts",
    "Fresh local clone at the recorded SHA. Run cargo build --locked --workspace, uv sync --locked, npm ci and npm run build; compare process and live HTTP evidence.",
    "All three components built from locked inputs. Rust owns lifecycles, HTTP and PostgreSQL; its supervised Python process handles the versioned operations; the React client used live API responses.",
    ["repository/clean-checkout.log", "repository/build-rust.log", "repository/build-python.log", "repository/build-dashboard.log", "rust/10-live-worker-and-queue-probe.log"])
add("A02", "Implementation inventory, dependency relationships and placeholders", "crates/local-ai; python/local_ai_worker; dashboard/src; Cargo.lock; uv.lock; dashboard/package-lock.json",
    "git ls-files; rg for TODO/FIXME/placeholder/unimplemented paths, registry/routes; cargo tree --locked --depth 1; trace dashboard client and worker dispatch.",
    "Tracked components and locks were present. No placeholder feature handlers or component-level dependency cycle was identified. Healthz is a static liveness response. The audit did not exhaustively prove dependency minimality or dead-code absence.",
    ["repository/source-inventory.log", "security/architecture-defenses.log"], "PARTIAL", "", "Use language-specific unused-code/dependency analysis in CI; confirm each candidate by reachability review.")
add("A03", "Hosted CI execution", ".github/workflows/{ci,install}.yml",
    "Read both workflows and match commands to locally executed invocations.",
    "Workflow definitions include Rust, worker, npm, PG E2E and distro/runner matrices. No hosted run of this exact commit was verified.",
    ["repository/source-inventory.log"], "NOT VERIFIED", "", "Run and retain hosted workflow results for the release commit.")

ml = root/"evidence/ml/FINDINGS.md"
for line in ml.read_text().splitlines():
    if not line.startswith("| ML-"):
        continue
    id_, feature, method, result, status, closure = [part.strip() for part in line.strip("|").split("|")]
    links = ["ml/" + path for path in re.findall(r"\]\(([^)]+)\)", method)]
    method = re.sub(r"\[[^]]*\]\([^)]+\)", "", method).strip(" ·")
    source = ", ".join(re.findall(r"`([^`]*(?:\.py|\.rs)[^`]*)`", method)) or "python/local_ai_worker"
    add(id_, feature, source, method, result, links, status, "Medium" if status=="FAIL" else "", closure if status=="FAIL" else "")

rust = root/"evidence/rust/FINDINGS.md"
for line in rust.read_text().splitlines():
    if not re.match(r"\| R\d", line):
        continue
    id_, display, src, observed, rest = [part.strip() for part in line.strip("|").split("|")]
    feature, state = display.rsplit(" — ", 1)
    status = state.split(",")[0]
    severity = state.split(", ")[1] if ", " in state else ""
    evidence = ["rust/" + path for path in re.findall(r"\]\(([^)]+)\)", rest)]
    closure = re.sub(r"\[[^]]*\]\([^)]+\)", "", rest).strip(" .·")
    add(id_, feature, src, "Independent Rust specialist performed the commands recorded in the linked transcript or harness.",
        observed, evidence, status, severity, closure if status in {"FAIL", "NOT VERIFIED"} else "")

data = ["data/data-cli.log", "data/audit_data_cli.py"]
add("D01", "Four real ingestion formats and cleaning/filter/dedup", "python/local_ai_worker/data.py:75–266",
    "Run audit_data_cli.py with real JSONL, CSV, TXT and PyArrow Parquet files through Rust prepare_dataset.",
    "All four formats retained the expected records. BOM, CRLF, NFC, NUL removal, cross-format dedup and filtering matched independent fixture counts.", data)
add("D02", "Streaming behavior and record limits", "python/local_ai_worker/data.py:36–195,221–273,447–493",
    "Run the 82,000-record, 16.15 MB fixture and malformed/bound cases through actual CLI prepare and verify.",
    "Finished in 8.66 s on the exploratory host. Peak children RSS reported 216,632 KiB across the harness. Invalid limits/records failed without publication. This is bounded-path execution evidence rather than an asymptotic memory proof.", data)
add("D03", "Seeded splitting, token IDs, adjacent packing and repeatability", "python/local_ai_worker/data.py:277–444; python/local_ai_worker/batches.py",
    "Prepare duplicate workspaces in separate worker invocations, inspect manifests and PyArrow values, repeat with preserved tokenizer bytes and empty validation split.",
    "Same seed produced identical fingerprints and expected fixed windows. Standard tokenizer reuse preserved artifact bytes and vocabulary. Empty validation was handled when requested.", data)
add("D04", "Dataset manifest hashes and no-clobber publication", "python/local_ai_worker/data.py:447–630; python/local_ai_worker/paths.py:102–130",
    "Verify prepared datasets, mutate bytes and check rejection; concurrently submit two prepare processes against the same output directory.",
    "Digest changes were rejected. One concurrent publish succeeded and the loser did not replace it or leave a published artifact.", data)
add("D05", "Manifest semantic verification", "python/local_ai_worker/data.py:501–630",
    "Change document metadata in the audit fixture and check verifier behavior with stale and refreshed fingerprints.",
    "Changed bytes and stale fingerprint were rejected; with a refreshed fingerprint the verifier accepted inconsistent document metadata.", data,
    "PARTIAL", "Low", "Validate all derivable counts and clearly define which metadata cannot be independently checked without sources.")
add("D06", "Byte-compatible tokenizer reuse without silent data loss", "python/local_ai_worker/data.py:327–345,395–429",
    "Prepare and verify a fixture with a valid external tokenizer configured for truncation. Compare packed IDs to untruncated reference IDs.",
    "A 95-token document was written as three content tokens. Prepare and verify both succeeded. The data pipeline accepts the tokenizer's embedded truncation behavior.", data,
    "FAIL", "High", "Disable or reject truncation/padding options for reused tokenizers and require full-token parity on long documents in both splits.")
add("D07", "Ingestion cancellation and temporary data cleanup", "python/local_ai_worker/data.py:447–493; crates/local-ai/src/worker.rs:163–179,378–387",
    "Interrupt actual prepare_dataset with SIGINT after the logged 10,000-record ingestion event. Inspect output and hidden scratch artifacts.",
    "The CLI exited canceled without a published dataset. A hidden directory retained a 3.39 MB raw-text SQLite spool and a journal.", data,
    "FAIL", "Medium", "Exercise cancellation and hard-crash recovery, then prove all orphaned scratch files are removed without deleting active work.")
api = ["integration/postgresql-and-corpus-v2.log", "integration/run_postgres_v2.sh", "integration/verify_real_v2.py"]
add("E01", "Clean PostgreSQL migrations, runtime job API and persistence", "crates/local-ai/src/api{.rs,/db.rs,/deployments.rs}; crates/local-ai/migrations",
    "Run verify_api.py --verify-tls in a fresh Unix-socket PostgreSQL database and query live migration/catalog records.",
    "Projects, sources, deployment records and jobs persisted. Migrations 1, 2 and 3 applied. Standard API suite passed auth, TLS, rotation, source limits, crash recovery, cancel, download and deployment checks.", api)
add("E02", "Published corpus end-to-end, genuine updates and bitwise restart", "crates/local-ai/src/api.rs; python/local_ai_worker/{data,model,training,operations}.py",
    "Run verify_real_v2.py using an independently downloaded NLTK Gutenberg copy of Jane Austen's Emma, log HTTP actions and compare serialized tensors and file hashes.",
    "887,071 bytes uploaded; 14,174 distinct retained input records; 20,856 model parameters. All 17 serialized tensors changed during 160 updates. Canceled/resumed and uninterrupted weights matched SHA-256. Validation and FP32/INT8 reload/inference succeeded.", api)
add("E03", "Concurrent HTTP inference submissions and deployment lifecycle", "crates/local-ai/src/api/deployments.rs; crates/local-ai/src/api.rs:992–1136",
    "Register a real INT8 deployment and concurrently submit two generate requests via ThreadPoolExecutor; poll distinct persisted job IDs.",
    "Both requests returned accepted, distinct jobs and both completed with token output. Scheduler serializes work within one project. This is a concurrent-client smoke check.", api)
add("E04", "GGUF acceptance and default llama.cpp compatibility for a valid decoder", "python/local_ai_worker/gguf_export.py:55–210; model.py:30–66; docs/implementation/gguf.md",
    "Export valid d_model=24, n_heads=4 models from real CLI/API and browser jobs. Run pinned llama-completion with default, explicit context, one-token prompt, and flash-attention off.",
    "Export reported success. CPU llama.cpp default/auto flash attention aborted on a 16-byte Q stride assertion at head dimension 6. Explicit context and a one-token prompt still aborted. Flash attention off generated successfully.", api + ["integration/gguf-context-matrix.log"],
    "FAIL", "High", "Enforce and document the supported shape/runtime matrix, or make default CPU inference work for every accepted export; cover head dimension 6 and an aligned control.")
b = ["browser/browser-workflow-v2.log", "browser/verify_browser_v2.py"]
add("B01", "Browser login, overview, hardware, settings and project creation", "dashboard/src/App.tsx:11–165,238–324; dashboard/src/api.ts",
    "Real Chromium login with invalid and valid tokens. Create and select a project in the served app, navigate Overview, Hardware and Settings.",
    "Expected authentication error rendered; valid token enabled workflows; x86_64 and PostgreSQL details rendered, and the created project appeared as active.", b)
add("B02", "Browser dataset preparation, validation feedback, model factory and registry", "dashboard/src/workflows.tsx:107–244",
    "Upload actual Emma text with browser file input, submit with missing sources, select source, prepare/verify, and create a model.",
    "Missing-source feedback rendered, real prepare/verify and create jobs succeeded, and prepared dataset/model artifacts appeared in lists.", b)
add("B03", "Browser training, live monitoring, cancel/resume, checkpoints and evaluation", "dashboard/src/workflows.tsx:246–344,532–end; dashboard/src/runs.tsx:29–222",
    "Submit actual full fine-tuning, wait on the real loss canvas, use Cancel and Resume controls, open Checkpoints and evaluate.",
    "Chart rendered updates through step 178. Training canceled and resumed to step 1,500. Checkpoint appeared and validation results included perplexity.", b + ["browser/experiment.png"])
add("B04", "Browser export, deployment controls and generated text", "dashboard/src/workflows.tsx:346–529",
    "Submit all three export formats in Chromium, register INT8 model, disable/enable it, select it and generate text.",
    "All export jobs completed. The enable/disable control changed state and enabled deployment produced six token IDs in the UI.", b)
# The ancillary download and responsive observations are loaded after their live probes.
extra = root/"evidence/browser/ancillary.json"
if extra.exists():
    for x in json.loads(extra.read_text()):
        add(*x)

se = ["security/live-defenses.log", "security/runtime_checks.py"]
add("S01", "Secure binding, token file and TLS policy", "crates/local-ai/src/api.rs:235–341,390–478",
    "Run runtime_checks.py against independent PG/API. Test permissive token file, symbolic link, plaintext nonloopback, missing TLS flags, wrong token, correct token and rotation.",
    "Insecure startup settings were refused. Verified HTTPS worked. Rotation invalidated the old token after restart, and authenticated routes rejected missing/incorrect tokens.", se)
add("S02", "Authorization scope and namespace isolation", "crates/local-ai/src/api.rs:454–478,547–724; docs/security/README.md",
    "Live unnamed and authenticated artifact requests, cross-project path reads and locally planted benign symlink fixtures.",
    "Unauthorized requests and cross-project paths were rejected or absent. One bearer token is intentionally an administrative credential for the entire instance. Multi-user ACLs are outside the described single-operator scope.", se)
add("S03", "Audit records and secret boundaries", "crates/local-ai/migrations/0001_registry.sql:36; crates/local-ai/src/api.rs:797–820; crates/local-ai/src/worker.rs:193–269",
    "Inspect PG audit_log for successful project/source/job actions; observe the actual worker environment and privilege flags using a disposable non-secret marker.",
    "Success events were present and worker omitted parent marker and database credentials. Authentication denials do not produce durable audit events.", se,
    "PARTIAL", "Low", "State the security-event logging policy explicitly and verify any required rejection events without persisting tokens.")
add("S04", "Transactional consistency of uploaded artifacts and audit records", "crates/local-ai/src/api.rs:727–790",
    "Use real PostgreSQL to inject a disposable audit-insert fault while uploading a benign file. Query artifact and audit state, then retry.",
    "Upload returned HTTP 500 although the artifact remained readable (200), retry returned 409, and zero upload audit rows were present.", se,
    "FAIL", "Medium", "Prove retries and reconciliation are correct for publish/audit/fsync failures, with audited state or a clear recoverable status.")
add("S05", "Supply-chain advisory checks", "Cargo.lock; uv.lock; dashboard/package-lock.json",
    "Run Python OSV querybatch scanner on Cargo.lock, uv audit --locked, and npm audit --package-lock-only --json.",
    "Zero known affected entries among 229 Rust versions, 36 scanned Python dependencies, and the npm lock. These are advisory checks at audit time.", ["security/osv-audit.log", "security/uv-audit.log", "security/npm-audit.log"])
add("S06", "Remote rank authentication and Gloo data plane", "crates/local-ai/src/distributed.rs:336–405,530–656,699–806; docs/deployment/distributed.md",
    "Execute fresh two-VM training over a private interface using pinned SSH host key and an ephemeral restricted client key; run lease and heartbeat tests.",
    "Authenticated SSH registration and lease/reaping checks passed. Gloo traffic requires the documented trusted private network and supplies no independent channel authentication or encryption.",
    ["rust/09-ssh-setup.log", "rust/11-two-vm-gloo.log", "repository/rust-quality.log"])
for id_, distro, name in (("P01","Ubuntu 24.04","ubuntu-24.04"),("P02","Debian 12","debian-12"),
                          ("P03","Ubuntu 22.04","ubuntu-22.04"),("P04","Debian 13","debian-13")):
    add(id_, distro+" x86-64 installer and removal", "scripts/{install,local-ai-launch,test-install}.sh; .github/workflows/install.yml",
        "Run the unprivileged x86-64 Docker installer audit suite from the verified archive using run_container_v3.sh.",
        "Fresh native-architecture userspace build and installed CPU model creation succeeded. Verified dashboard activation, failed upgrade preservation, rollback and uninstall with data retained.",
        ["packaging/install-"+name+"-v3.log", "packaging/run_container_v3.sh", "packaging/container_install_probe_v3.sh"])
add("P05", "Upgrade migrations and database-compatible rollback procedure", "scripts/install.sh; crates/local-ai/migrations; docs/deployment/README.md",
    "Build and install ancestor 8dd268a then audit HEAD on Ubuntu with disposable PostgreSQL. Upgrade and restore database backup during rollback.",
    "Migrations changed from 1/2 to 1/2/3 and project/source data persisted. Old executable refused schema v3 after binary-only rollback. Restoring the backup returned old service health and retained data; this requirement is documented.",
    ["packaging/revision-upgrade.log","packaging/revision_upgrade_probe.sh"])
add("P06", "Source archive checksum and reproducibility", "scripts/package.sh:10–30; docs/deployment/README.md:29–32",
    "Rebuild two packages from the same clean revision, verify ZIP/tar inventory and SHA-256, repeat package.sh under umask 077; cmp archives.",
    "Normal-umask packages matched the delivered archive. Restrictive umask changed member modes and bytes; byte-for-byte reproducibility across supported shell contexts failed.",
    ["packaging/source-package.log", "packaging/umask-package.log", "packaging/package_probe.sh"],
    "FAIL", "Medium", "Normalize emitted modes and prove identical SHA-256 under normal and restrictive umasks.")
add("P07", "Native ARM64 installation and runtime", "rust-toolchain.toml; pyproject.toml; .github/workflows/install.yml",
    "Cross-build/link aarch64-unknown-linux-gnu and identify binary with file. Check VM host architecture and installed distro userspaces.",
    "Cross-linking verifies the Rust artifact target only. Available executable environments for the audit were x86-64. Native ARM64 installation, worker numerics, API, recovery and performance remain open.",
    ["repository/aarch64-link.log","rust/04-runtime-interface.log"], "NOT VERIFIED", "",
    "Use native ARM64 Ubuntu and Debian release runners to run installer, end-to-end, resource and performance suites.")
add("F01", "4-vCPU/8 GiB and 8-vCPU/16 GiB workloads", "tests/e2e/benchmark_cli.py; docs/benchmarking/ubuntu-24.04-x86_64-8vcpu-16g.md",
    "Fresh release build at 37e31c3; three repeats per setting under taskset/systemd CPU and memory limits on an eight-vCPU x86-64 VM.",
    "Measured dataset, train/eval, CPU utilization, peak/average RSS and checkpoint wall time. Median train totals 3,220 / 3,305 / 3,274 tokens/s for (4/8,4 threads), (8/16,4 threads), and (8/16,8 threads).",
    ["performance/remote-retry.log","performance/4cpu.json","performance/8cpu.json"])
add("F02", "Single-rank versus two-rank CPU scaling", "tests/e2e/benchmark_distributed.py; crates/local-ai/src/distributed.rs",
    "Run repeated fixed-global-batch Gloo bench with two threads per rank; independently run a toy Rust-coordinated comparison on two VMs.",
    "Same-VM medians 53,574 and 46,061 train tokens/s, yielding 0.860× speedup and 43.0% efficiency. Two-VM end-to-end wall efficiency 33.3% in one sample.",
    ["performance/remote-retry.log","performance/distributed.json","rust/11-two-vm-gloo.log"])
add("F03", "16-core / 32 GiB and native ARM64 performance", "tests/e2e/{benchmark_cli,benchmark_distributed}.py; ROADMAP.md",
    "Check available cloud sizes; fresh benchmark uses maximum eight x86-64 vCPUs and native host is x86-64.",
    "No usable native ARM64 or 16-core machine was present. There is no performance evidence for those tiers.",
    ["performance/remote-retry.log","repository/aarch64-link.log"], "NOT VERIFIED", "",
    "Run the fixed and scaled workloads under dedicated 16-core/32 GiB and native ARM64 environments and publish raw samples.")
add("F04", "Benchmark representativeness and estimators", "tests/e2e/{benchmark_cli,benchmark_distributed}.py; docs/benchmarking",
    "Compare sample configs, timing boundaries, raw histograms and RSS/CPU formulas with docs and repeat sample sizes.",
    "Implementation reports real measurements. Older contended smokes and mixed-revision/scope results cannot isolate hardware scaling. RSS is sampled and can count shared pages; startup is included in CLI totals; rank-zero rate differs from slower peer timing.",
    ["performance/4cpu.json","performance/8cpu.json","performance/distributed.json","rust/11-two-vm-gloo.log"], "PARTIAL", "",
    "Keep scoped results, and add repeated controlled measurements using the same data, commits, backend, affinity and timing boundary.")
add("Q01", "Static analysis and tests at the audited commit", "crates/local-ai/tests; tests; dashboard/src/App.test.tsx",
    "Run cargo fmt, Clippy -D warnings, cargo test; uv lock, Ruff lint/format and pytest with live llama-server; npm lint/test/build.",
    "24 Rust, 39 Python and five dashboard tests passed. Browser Vitest fixtures and some protocol test workers simulate boundaries; fresh binary/DB/browser runs independently covered the real paths.",
    ["repository/rust-quality.log","repository/python-quality.log","repository/build-dashboard.log","integration/fresh-cli.log"])
add("Q02", "Coverage and blind spots", "tests; crates/local-ai/tests; dashboard/src/App.test.tsx; .github/workflows",
    "Map source and existing test assertions to audited negative probes and compare coverage evidence.",
    "Found meaningful numerical, recovery and process tests. Green suites missed tokenizer truncation, hidden ingestion data, resumed job capacity, upload fault consistency, packaging umask and unaligned GGUF compatibility. No line/branch-artifact evidence supported a coverage percentage.",
    ["security/test-inventory.log","data/data-cli.log","security/live-defenses.log","integration/gguf-context-matrix.log"], "PARTIAL", "",
    "Add independent negative regression checks for the documented defect list and retain actual coverage artifacts if reporting coverage.")
add("DOC01", "Documentation accuracy and scope", "README.md; ARCHITECTURE.md; ROADMAP.md; docs/{architecture,implementation,deployment,benchmarking,security}",
    "Compare build/install/CLI/API and profiling chapters against observed runs and source. Inspect GGUF and tokenizer compatibility notes and package repeatability wording.",
    "Principal architecture and operating procedures matched. Docs need the accepted-but-truncated tokenizer case, default GGUF constraint, scope of verification, and packaging reproducibility condition. Native ARM64 and largest benchmark remain explicitly open.",
    ["repository/source-inventory.log","integration/gguf-context-matrix.log","data/data-cli.log","packaging/umask-package.log"], "PARTIAL", "",
    "Update the affected contracts after defect corrections and distinguish tested configurations in the release documentation.")

accepted={"PASS","PARTIAL","FAIL","NOT VERIFIED","NOT APPLICABLE"}
assert all(r["status"] in accepted for r in rows)
assert len({r["id"] for r in rows})==len(rows)
counts = {status: sum(r["status"]==status for r in rows)
          for status in ("PASS","PARTIAL","FAIL","NOT VERIFIED","NOT APPLICABLE")}
(root/"evidence/findings.json").write_text(json.dumps({"counts":counts,"findings":rows},indent=2)+"\n")
parts=["# Feature verification","",
       "Snapshot `37e31c35ac0330b1dfb8ef3467b50e10ab66e20d`. Each row is counted once. Linked logs contain exact command arguments, test payloads where relevant, outputs and exit statuses. A probe can exit zero while intentionally documenting a product failure.","",
       " · ".join(f"{status} **{qty}**" for status,qty in counts.items()),""]
for r in rows:
    links=" · ".join(f"[{Path(e).name}](evidence/{e})" for e in r["evidence"])
    parts.extend([f"### {r['id']} · {r['feature']}","",
        f"**{r['status']}**"+(f" · {r['severity']}" if r["severity"] else ""), "",
        f"**Source** {r['source']}", "", f"**Verification** {r['method']}", "",
        f"**Observed** {r['result']}", "",
        *([f"**Closure** {r['closure']}", ""] if r["closure"] else []),
        links,""])
(root/"FEATURE_VERIFICATION.md").write_text("\n".join(parts))
print(json.dumps(counts))
