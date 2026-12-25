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
decflow "which of these need an answer today?" mail/*.txt
decflow "who should answer, how urgent is it, are they about to leave us?" --lines tickets.jsonl
decflow "write a friendly reply" mail/17.txt
```

decflow chooses its own command. The small model reads the request and picks a route, and the choice is printed so that you
can check it or type it yourself next time:

| The request | What runs |
|---|---|
| one yes-or-no question, or items to keep or leave out | `is` |
| labels, ratings, several questions | `tag` with a pack in `.decflow/packs` that covers it |
| the same, and no pack covers it | `draft`: a large model writes the pack once, then `tag` |
| something to write, sum up or work out | `ask`, a large model |
| something to look up, change or build elsewhere | your connected tools and agents, [step by step](#links-tools-and-agents) |

Every drafted pack becomes a route, so the next request like it needs no large model to set it up. Packs are plain text: read
and correct them. It chose right for [120 of 120 requests](benchmarks/README.md#choosing-the-command) written by another
model that had not seen how it chooses.

## Or ask directly

**`is`** is grep by meaning. It prints the items that match, or `yes` or `no` for a single piped text, and exits 0 for
yes, 1 for no, 2 for an error. `-v` prints the ones that are not a yes.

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

**`tag`** answers all the questions of a pack and adds them to each record. `decflow draft "..." > triage.toml` writes a pack
from a request, or write one yourself:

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

All three take files (text, PDF, png, jpg, webp, gif, mp3, wav, ogg, flac, mp4, mov, webm), folders, `--lines` or stdin, judge 16 items at a time, keep the order, and print JSON lines with `--json`.
`--sure` adds how sure the small model was, from 0 to 1, so you can check only the rest: `decflow tag triage.toml -l mail.txt --sure | jq -c 'select(.sure < 0.9)'`.
For thousands of short texts, `--batch 10` puts ten in one call: [two to three times faster](benchmarks/README.md#several-items-in-one-call), but the model then sees other items beside the one it judges.
An item that fails is reported on stderr and left out, and the exit code is 2.

### Big piles

```sh
decflow is "Does it renew by itself?" contracts/ --estimate    # tries 50, then says about what all of them cost, and how long they take
decflow is "Does it renew by itself?" contracts/ > renews.txt  # stopped halfway? Run it again, and it goes on from there
decflow is "Does it renew by itself?" contracts/ --where       # contracts/acme.txt:812: This Agreement renews for successive terms …
```

- **Nothing is left out in silence.** A folder means every file in it and below. A file that cannot be read is named. Hidden files, `target`, `node_modules` and `__pycache__` are not read.
- **Nothing is paid for twice.** decflow keeps every answer in `~/.decflow/answers`, under a hash of the model, the text and the question, without the text. A text that comes up again costs nothing, and next month only the new files do. `--fresh` asks again.
- **A file can be longer than the model can read.** Up to 600 KB is read whole. In a longer file the small model first searches all of it for the passages that bear on the question.
- **Every answer can show its line.** `--where` narrows the file down to the sentence that gives the answer. That reads each file a second time.

## Links, tools and agents

Paste a link wherever a file can go, or into the request:

```sh
decflow "is this urgent? https://github.com/acme/app/issues/412"
decflow is "Do we have to act on this?" https://linear.app/acme/issue/ENG-12
```

decflow reads it with the first of these that works: a rule in `~/.decflow/links.toml`, the `gh` command for GitHub, a
connected MCP server, or the plain web page. For a server, the small model picks the tool, and the way that worked
is saved as a rule, so the next link like it needs no model. A rule can also name a command of yours:

```toml
[[links]]
match = "https://jira.acme.com/browse/{key}"
run = [["jira", "issue", "view", "{key}", "--plain"]]
```

Connect what it may use, once:

```sh
decflow mcp add --name linear --url https://mcp.linear.app/mcp --auth-env LINEAR_API_KEY
decflow acp add claude           # or agy, codex, gemini, goose, any of the agents on agentclientprotocol.com
```

Then ask for work. The small model chooses each next step, a large one fills in the arguments, the agent writes the code:

```sh
decflow "which known issue explains why Safari users cannot log in?"
decflow "fix https://github.com/acme/app/issues/412" --allow-mutating --check "cargo test"
```

- Without `--allow-mutating`, tools that can change something are not offered, and an agent that asks for permission is refused.
  That relies on the agent asking. For work you do not trust, use a container.
- `--check` is a command that must succeed. If it fails, its output goes back to the agent, up to three times.
- An agent brings its own tools, skills and sign-in. Sign in to it once before you connect it.
- What a link or a tool returns is marked as untrusted, and every step is kept: `decflow sessions show ID`.

## Make a pack better

```sh
decflow sharpen triage.toml mail/*.txt > better.toml            # no labels needed: it asks you what the questions leave open
decflow teach triage.toml mail/17.txt team=billing angry=no     # what is right. Teach some that it got right, too
decflow teach triage.toml                                       # new questions, kept only if they are clearly better
decflow check --pack triage.toml                                # mistakes, found without calling a model
decflow eval --pack triage.toml --dataset labelled.jsonl        # which questions go wrong
decflow refine --pack triage.toml --dataset labelled.jsonl --out better.toml
```

`sharpen` has a large model write other versions of each question and lets all of them answer the same items. Where they
disagree, your question is ambiguous, so it shows you the one item that divides them most, at most two for each question. On 34
questions about merger contracts, at most two answers each cut the mistakes on 59 contracts it had not seen
from 253 to 164 ([how it was tested](benchmarks/sharpen/README.md)). It cannot see a mistake that every version makes.

If nobody is there to answer (`--ask 0`), `sharpen` keeps your question and two of its versions. The three vote in one call, which costs about
twice as much as one question. An item on which they disagree goes to the large model. On the same contracts mistakes fell from 253 to 186
by voting, and to 158 with 15% of the items passed on.

`teach` keeps the examples in `triage.examples.jsonl` and needs ten or more. It uses `refine`, which rewrites the worst questions and
keeps a rewrite only if it helps on examples it has not seen.

## Good for

Sorting tickets, mail, logs and scans. A gate in CI. Filtering a large pile before an expensive model reads it. Choosing
which tool or agent runs next (`decflow route`).

The small model is not for writing, arithmetic, or anything whose answer you cannot list beforehand.

## Inside LangGraph, ADK and coding agents

decflow takes over the points where a graph or an agent decides. Your framework keeps the rest. On 740 items in three jobs it was
right 94% of the time, against 95% for a large model in the same place:

| | Cost | Typical wait |
|---|---|---|
| Refund desk in LangGraph | $0.15 per 1,000, not $1.33 | 0.3 s, not 4.3 s |
| Front desk with eight agents in Google ADK | $0.11, not $1.24 | 0.2 s, not 2.7 s |
| Check of each command before a coding agent runs it | $0.12, not $0.93 | 0.1 s, not 3.6 s |

```python
app = App(name="desk", root_agent=front_desk, plugins=[DecflowPlugin()])                          # Google ADK
graph.add_conditional_edges("read", decide("Which desk?", {"billing": "charges", "travel": "trips"}, text="message"))   # LangGraph
```

[The plugins](python/README.md), and [the graphs, the data and what to keep in mind](benchmarks/graphs/README.md)

## Plug it in

| | |
|---|---|
| Claude, Cursor, any MCP app | `claude mcp add decflow -- decflow serve`, or command `decflow` with argument `serve` |
| Google ADK, LangGraph | `pip install "decflow[adk,langgraph] @ git+https://github.com/vamsiramakrishnan/decflow#subdirectory=python"` |
| Coding agents | `npx skills add vamsiramakrishnan/decflow` |
| GitHub | `uses: vamsiramakrishnan/decflow@main` with `gemini-api-key` and `run` |
| Spreadsheets | `duckdb -c "copy (from 'in.csv') to 'in.jsonl'"`, then `decflow tag`, then the same way back |
| Scripts | results on stdout, problems on stderr, `--json` for one line per item |
| Rust or WebAssembly | `decflow-core` has no network or system calls: bring your own model |
| Tools and agents | `decflow acp add`, `mcp add`, `a2a add`. For a fixed set of steps, a router pack with `decflow route` and hooks that can refuse |

## Work on decflow

```sh
git clone https://github.com/vamsiramakrishnan/decflow && cd decflow
cargo test --workspace           # needs no key: a stand-in plays the model
cargo run -- is "Is this a question?" README.md
```

`crates/decflow-core` decides, `crates/decflow-providers` talks to models and tools, `crates/decflow-cli` is the command.
Rules that must hold are in [AGENTS.md](AGENTS.md). A tag `v*` publishes a release. The site is `docs/index.html`.

[Site](https://vamsiramakrishnan.github.io/decflow) · [Reference](docs/reference.md) · [How it was built](docs/blog/building-decflow.md) · Apache-2.0
