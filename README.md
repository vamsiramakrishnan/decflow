# decflow

Ask a question about any text or picture. Get a label back, not an essay.

```sh
git diff | decflow is "changes how people log in" && echo "needs a security review"
```

A small, fast model answers. When it is unsure, a large one is asked. On five labelled sets this came within about three
points of the large model alone, for a third to an eighth of the price ([benchmarks](benchmarks/README.md)).

## Install

```sh
curl -fsSL https://raw.githubusercontent.com/vamsiramakrishnan/decflow/main/setup.sh | sh
export GEMINI_API_KEY=...        # from https://aistudio.google.com/apikey
```

Linux and macOS, one file, nothing else to install. From source: `cargo install --git https://github.com/vamsiramakrishnan/decflow decflow-cli`.

No Gemini key? `export DECFLOW_MODEL=ollama/llama3.3`, or a `claude-` or `gpt-` model with its own key. That model then
answers everything: it works, but without the speed and price of the small one.

## Three commands

**`is`** is grep by meaning. It prints the items that match, or `yes` or `no` for a single piped text, and exits 0 for
yes, 1 for no, 2 for an error.

```sh
decflow is "asks for a refund" --lines tickets.txt
tail -f app.log | decflow is "a customer would notice this" --lines
decflow is "shows a person" photos/*.jpg > people.txt
```

**`pick`** chooses one label and prints it, then a tab and the item. Give a label a meaning when its name is not enough.

```sh
decflow pick "What is this?" invoice,receipt,letter scans/*.png
decflow pick "Who should answer?" "billing=money or invoices,support=something is broken,sales" < mail.txt
```

**`tag`** answers many questions at once. The questions live in a file, a pack.

```toml
# triage.toml
name = "triage"

[[checks]]
kind = "noul"                    # yes or no
key = "angry"
instructions = "Is the customer angry?"

[[checks]]
kind = "permuted_choice"         # one of several
key = "team"
instructions = "Who should answer?"
criteria = { billing = "money or invoices", support = "something is broken" }
```

```sh
decflow tag triage.toml --lines tickets.jsonl
{"id":1,"body":"Charged twice!","angry":"yes","team":"billing"}
```

All three take files, `--lines` or stdin, judge 16 items at a time, keep the order, and print JSON lines with `--json`.
An item that fails is reported on stderr and left out, and the exit code is 2.

## Make a pack better

```sh
decflow check --pack triage.toml                                # mistakes, found without calling a model
decflow eval --pack triage.toml --dataset labelled.jsonl        # which questions go wrong
decflow refine --pack triage.toml --dataset labelled.jsonl --out better.toml
```

`refine` rewrites the worst questions and keeps a rewrite only if it helps on examples it has not seen.

## Good for

Sorting tickets, mail, logs and scans. A gate in CI. Filtering a large pile before an expensive model reads it. Choosing
which tool or agent runs next (`decflow route`).

Not for writing, arithmetic, or anything whose answer you cannot list beforehand.

## For coding agents

Results go to stdout, problems to stderr. [SKILL.md](SKILL.md) is the skill, `decflow schema cascade` prints the format
of a pack, `decflow doctor` checks the Gemini key and the settings.

## Embed and extend

| | |
|---|---|
| Rust or WebAssembly | `decflow-core` has no network or system calls: bring your own model |
| Another program | `decflow serve`, JSON-RPC over stdin and stdout |
| Tools and agents | `decflow route` calls programs, MCP, A2A and ACP, with hooks that can refuse |

[Reference](docs/reference.md) · [How it was built](docs/blog/building-decflow.md) · Apache-2.0
