---
name: decflow
description: Run the native Rust decflow decision-model harness (`decide`, `cascade`, `route`, `replay`, `run`, `mcp list`, `a2a card`, `serve`, `sessions`, `status`, `doctor`, `schema`) to orchestrate local tools (`subprocess`, `bash`), MCP servers (2026 stateless & 2025 legacy), downstream coding harnesses via ACP (with permission gating), and remote A2A v1.0 agents using declarative TOML/JSON packs and strict 3-lane provenance.
---

# `decflow` Native Decision Harness Skill

Single native Rust binary (`decflow`, `4.92 MiB`, `~2.8 ms` cold start, Apache-2.0).

```bash
decflow status --json
decflow doctor --live --json
decflow decide --input diff.txt --question "Next handler?" --options '{"unit_tests":"Small fix","acp_harness":"Code edit","human_review":"Auth/billing"}'
decflow cascade --pack packs/contractnli_audit.toml --input nda.txt
decflow route --pack packs/vendor_review.toml --input packet.txt --session s1 --verbose
decflow route --pack packs/vendor_review.toml --input packet.txt --resume s1
decflow replay s1 --pack vendor_review
decflow mcp list --url http://127.0.0.1:8080/mcp --mode stateless
decflow a2a card http://127.0.0.1:8081
decflow run --pack packs/cdi_icd10.toml --input note.txt
decflow serve
```

## Guardrails
- `DelegateEnvelope` (`decflow.delegate.v1`) never contains Lane 3 (`scratchpad`, scores, probabilities, or traces) across `subprocess`, `bash`, `mcp`, `acp`, or `a2a`.
- `mutating=true` tools stay hidden unless `--allow-mutating` is passed; ACP `session/request_permission` and `fs/write_text_file` reject writes when `allow_mutating=false`.
- Read `llms.txt` and `AGENTS.md` before modifying `decflow`.
