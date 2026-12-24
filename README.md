# decflow

Ask a question about any text, PDF, picture, call or video. Get a label back, not an essay.

```sh
git diff | decflow is "changes how people log in" && echo "needs a security review"
```

A small, fast model answers. When it is unsure, a large one is asked. Given one plain sentence and no examples, that was
level with the large model alone, give or take a few points, on eight of ten public sets, from support messages and terms of service to PDFs, phone
calls and video, for a third to a twelfth of the price. It was clearly behind on symptoms and old scans.
[The numbers](benchmarks/README.md#across-formats-and-fields).

## Install

```sh
curl -fsSL https://raw.githubusercontent.com/vamsiramakrishnan/decflow/main/setup.sh | sh
export GEMINI_API_KEY=...        # from https://aistudio.google.com/apikey
```

Linux and macOS, one file, nothing else to install. From source: `cargo install --git https://github.com/vamsiramakrishnan/decflow decflow-cli`.

No Gemini key? `export DECFLOW_MODEL=ollama/llama3.3`, or a `claude-` or `gpt-` model with its own key. That model then
answers everything: it works, but without the speed and price of the small one.

## Say what you want

```sh
decflow draft "who should answer our support mail, how urgent is it, are they about to leave us?" > triage.toml
decflow tag triage.toml --lines tickets.jsonl
{"id":1,"body":"Charged twice!","churn_risk":"no","team":"billing","urgency":"high"}
```

A large model turns the request into a short list of questions, once. The small one answers them about every item. The file
is plain text to read and correct. What has no fixed set of answers is left out, and it says so. Give `draft` a few typical
files after the request and the questions will fit them better.

## Or ask directly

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

**`tag`** answers all the questions of a pack, the file that `draft` writes. You can write one by hand too:

```toml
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

All three take files (text, PDF, png, jpg, webp, gif, mp3, wav, ogg, flac, mp4, mov, webm), `--lines` or stdin, judge 16 items at a time, keep the order, and print JSON lines with `--json`.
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

## Plug it in

| | |
|---|---|
| Claude, Cursor, any MCP app | `claude mcp add decflow -- decflow serve`, or command `decflow` with argument `serve` |
| Coding agents | `npx skills add vamsiramakrishnan/decflow` |
| GitHub | `uses: vamsiramakrishnan/decflow@main` with `gemini-api-key` and `run` |
| Spreadsheets | `duckdb -c "copy (from 'in.csv') to 'in.jsonl'"`, then `decflow tag`, then the same way back |
| Scripts | results on stdout, problems on stderr, `--json` for one line per item |
| Rust or WebAssembly | `decflow-core` has no network or system calls: bring your own model |
| Tools and agents | `decflow route` calls programs, MCP, A2A and ACP, with hooks that can refuse |

## Work on decflow

```sh
git clone https://github.com/vamsiramakrishnan/decflow && cd decflow
cargo test --workspace           # needs no key: a stand-in plays the model
cargo run -- is "Is this a question?" README.md
```

`crates/decflow-core` decides, `crates/decflow-providers` talks to models and tools, `crates/decflow-cli` is the command.
Rules that must hold are in [AGENTS.md](AGENTS.md). A tag `v*` publishes a release. The site is `docs/index.html`.

[Site](https://vamsiramakrishnan.github.io/decflow) · [Reference](docs/reference.md) · [How it was built](docs/blog/building-decflow.md) · Apache-2.0
