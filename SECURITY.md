# Security policy

`BE-07 · SECURITY POLICY · DISTRIBUTION: PUBLIC — UNRESTRICTED`

The product is a verifiable track record. Anything that lets an operator or
attacker falsify one is a critical vulnerability here, even if it would be
a curiosity elsewhere.

## Scope

In scope, in rough order of severity:

- **Chain forgery** — constructing or regenerating a ledger that verifies
  against a published head hash without being the recorded history.
- **Hash-material ambiguity** — two distinct `(event_type, t_appended,
  payload)` triples producing identical hash material, or any
  canonicalisation ambiguity that lets one committed forecast be revealed
  as another.
- **Commitment malleability** — a second `(payload, salt)` pair matching a
  published commitment.
- **Silent mutation** — any write path that edits, reorders, or deletes
  chained rows without `verify_chain()` (or a spec-conforming independent
  verifier) detecting it.
- **QC/trust bypass** — a single spoofed observation moving the belief
  state past the innovation gates and trust weighting.
- **Agent gate bypass** — any route by which the LLM agent's output reaches
  a ledgered write without a human decision.
- The ordinary kind: API auth bypass, injection, dependency issues.

## Reporting

Use GitHub's private reporting: **Security → Report a vulnerability** on
this repository. Please do not open a public issue for an exploitable flaw
in the chain format — published track records depend on it. You'll get an
acknowledgment within 7 days; fixes land as spec-governed changes (below),
and reporters are credited in the advisory unless they prefer otherwise.

## Supported versions

| Surface | Supported |
|---|---|
| Code | `0.1.x` (the `main` branch) |
| Ledger format | **v1**, frozen in [docs/LEDGER_SPEC.md](docs/LEDGER_SPEC.md) — verifiable forever, see below |

## Cryptographic upgrade path

v1 primitives: SHA-256 for chain links, commitments, and provenance hashes;
128-bit random salts for commit-then-reveal.

**Hashing upgrades.** SHA-256 has no known practical break relevant to how
the chain uses it (second-preimage resistance over short structured
strings); the format stays v1 while that holds. If migration ever becomes
prudent (SHA-3-256 and BLAKE3 are the natural candidates), the stability
promise in LEDGER_SPEC governs it:

1. The change ships as **spec v2** — version bump in the spec title, new
   hash function named explicitly, recorded in the ledger itself as a
   `NOTE` event.
2. The transition is append-only like everything else: the final v1 head
   hash is committed into the first v2 row's hash material. History is
   never re-hashed in place, rewritten, or truncated.
3. A verifier therefore checks v1 rows under v1 rules and v2 rows under v2
   rules, joined at one explicit cross-over row — old track records remain
   verifiable forever, under the algorithm they were committed with.

Salt or digest-length changes are format changes and follow the same v2
path. Nothing is ever "upgraded" by mutating stored rows.

**Encryption options.** The chain is tamper-*evident*, not secret —
confidentiality is deliberately optional and layered on top:

- **Today, in v1**: commit-then-reveal (LEDGER_SPEC §5) publishes proof a
  forecast existed without revealing it until resolution.
- **Today, at rest**: the SQLite file can live on encrypted storage (or
  SQLCipher) with zero format impact — verifiers hash the stored bytes
  after decryption.
- **Format-compatible future option**: encrypted payload columns. Because
  verifiers hash the stored payload bytes exactly as stored (LEDGER_SPEC
  §2), a ciphertext payload chains precisely like plaintext; revealing is
  then publishing the key. This would be documented as an operating
  convention — it requires no change to the frozen format.

Proposals for any of the above are welcome as issues; changes to safety
constants (Kelly caps, circuit breaker, probe thresholds) are governance
questions, not security reports — see [CONTRIBUTING.md](CONTRIBUTING.md).
