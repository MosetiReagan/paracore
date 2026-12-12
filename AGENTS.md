# Paracore engineering

Read ARCHITECTURE.md, ROADMAP.md, TASKS.md and the relevant subsystem contract before editing. Rust owns lifecycle, resource admission, job persistence and the public interfaces. Python runs only versioned, allowlisted ML operations. The dashboard only uses the Rust API.

Use worktrees for substantial parallel edits. Assign exclusive file ownership and record assignments in TASKS.md. Never commit datasets, weights, credentials, build outputs or virtual environments. Use an independent reviewer for substantial changes. Integrate by milestone, in dependency order, and rerun relevant checks after integration.

Run the commands in CONTRIBUTING.md. A milestone is VERIFIED only when its acceptance criteria have been exercised. Record measurements with their environment and workload. Preserve user changes. Never loosen acceptance criteria to pass a release gate.
