# Anchor log

`BE-06 · ANCHOR LOG · DISTRIBUTION: PUBLIC — UNRESTRICTED`

Chain heads recorded by `python main.py anchor`. Committing this
file to a public repository anchors the ledger outside the
operator's control ([docs/LEDGER_SPEC.md](docs/LEDGER_SPEC.md) §6):
backdating then requires forging third-party history.

Each row is also OpenTimestamps-stamped and Ed25519-signed into
[anchors/](anchors/) — `<first16-of-head>.ots` / `.sig`, exact signed
bytes (`black-entropy-anchor-v1\n<t>\n<length>\n<head>\n`) in `.msg`,
operator public key in `anchors/allowed_signers`;
`python main.py anchor verify` re-checks every row.

| anchored (UTC) | chain length | head hash |
|---|---|---|
| 2026-12-21T16:31:36.555350+00:00 | 16 | `909b75eac77d21b177b8a44eaa91c03081d725b9dd9554c7cfb64553860d80ab` |
| 2026-12-21T18:27:48.172383+00:00 | 17 | `c2b2f094e9fc0a27f0df8ac31976621b731e071ce1c9e27bf052033e59e4857f` |
| 2026-12-21T18:44:06.361426+00:00 | 18 | `6004ac925690af23a585719720aa097999abd554675931a6a3371a28c5f0b3a6` |
