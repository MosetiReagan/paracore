# Security audit

The audited trust model is a single operator. One bearer token administers the instance, and each project has a managed artifact namespace. The process boundary uses the same service UID with private process groups and no-new-privileges. It is not a multitenant sandbox. Distributed control uses pinned SSH over a private interface; Gloo collectives rely on trusted networking. [Security source review](evidence/security/architecture-defenses.log) · [Live controls](evidence/security/live-defenses.log) · [Worker process probe](evidence/rust/10-live-worker-and-queue-probe.log) · [Two-VM connection](evidence/rust/11-two-vm-gloo.log)

| Severity | Finding | Impact and closure evidence |
| --- | --- | --- |
| Critical | No critical defect demonstrated in the audited scope. | The audit did not establish a universal security guarantee. |
| High | D06 · silently truncated tokenizer reuse | Integrity of training input can be lost without warning. Require full-content token parity or an explicit rejection of incompatible tokenizer settings. |
| Medium | S04 · inconsistent file and audit state on upload error | A real PG write fault yielded HTTP 500, a readable artifact, HTTP 409 on retry and no audit row. Prove upload remains recoverable and auditable under a database or I/O fault. |
| Medium | D07 · abandoned raw dataset spool | A canceled worker left a hidden SQLite database and journal containing processed source text. Verify orphan cleanup after cancel and worker death, without touching active jobs. |
| Low | D05 · limited semantic dataset integrity | Hashes detect file changes, but the verifier accepted internally inconsistent metadata after fingerprint refresh. Add derivable-count validation and document assurance boundaries. |
| Low | S03 · missing durable rejection events | Successful changes were logged; auth denials had no associated entry. Establish the intended rejection-log policy and verify that needed events retain no credentials. |

Direct controls checked owner-only token files, symlink refusal, valid/invalid bearer authentication, HTTPS and opt-in nonloopback restrictions, token rotation, project path isolation, attachment downloads, and no-overwrite uploads. Tests used disposable localhost databases and harmless content. The API source and worker inspection found no credential material in spawned CPU jobs. [Results and exact commands](evidence/security/live-defenses.log) · [API suite](evidence/integration/postgresql-and-corpus-v2.log)

Advisory scans reported zero known findings for 229 Rust lock entries, 36 Python dependencies and the npm lock. The Rust result uses the OSV querybatch API. Advisory results are separate from application security findings. [OSV](evidence/security/osv-audit.log) · [uv audit](evidence/security/uv-audit.log) · [npm audit](evidence/security/npm-audit.log)
