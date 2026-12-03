# Locked dependency audit

On 2026-12-03 an OSV scan of 259 crates.io versions in Cargo.lock reported three entries.

| Package | Advisory | Resolution |
| --- | --- | --- |
| chrono 0.4.45 | RUSTSEC-2026-0543 | Replaced with the time crate for RFC 3339 API timestamps. The advisory covers Chrono maintenance status. |
| libsqlite3-sys 0.30.1 | RUSTSEC-2026-0459 | Removed the unused SQLite dependency from the lock by using SQLx's PostgreSQL driver directly. |
| rsa 0.9.10 | RUSTSEC-2023-0071 | Removed the unused MySQL dependency and its RSA crate from the lock. |

The Linux program linked Chrono. The SQLite and RSA versions appeared only in the resolved lockfile. The patched lock contains 229 crates.io versions. An OSV rescan reported zero affected packages.

SQL migrations are embedded in the API binary. A test compares their versions, descriptions, transaction flags, and SQLx checksums to SQLx's directory resolver. API timestamps retain their RFC 3339 encoding.

On the 8dd268a install snapshot, `uv audit --locked` reported zero known vulnerabilities or adverse project statuses in 36 packages. `npm audit --package-lock-only` also reported zero vulnerabilities. Rerun the dependency audits on a new release candidate.
