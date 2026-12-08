# Publication sanitization

The public distribution retains experiment evidence, runner code and upstream attribution.

- User-specific paths were replaced with neutral `/opt/qwen4` and `/workspace/qwen4-3070-speedup` locations. Runner paths can be supplied through environment variables.
- Windows counter hostnames and adapter LUIDs were replaced with stable anonymous labels; readings were preserved.
- Internal review instructions and handoff language were removed or rewritten as historical experiment descriptions.
- System inventories and source-search transcripts were excluded. Binaries, virtual environments, vendored repositories and model weights are not distributed.
- Prompts, measurements, failures, engine/model identifiers, credits and scientific limitations were retained. A script recomputes headline medians from request records.

Saved command paths are normalized examples. Original captures remain in a separate private archive. The source workspace had no Git history. This distribution starts a new, sanitized history under `majorminorlabs/research-qwen4-3070-speedup`.
