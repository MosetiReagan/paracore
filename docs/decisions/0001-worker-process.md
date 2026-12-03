# ADR 0001. Versioned worker process

Use one isolated Python process per operation. Exchange typed Rust envelopes and newline-delimited JSON. This avoids linking the Rust application to a Python runtime or a numerical backend. The process uses the same operating-system user unless operators configure separate isolation. Keep model artifacts outside PostgreSQL and avoid executable deserialization formats.

Changing required request fields, event framing, or existing field semantics requires a new protocol version.
