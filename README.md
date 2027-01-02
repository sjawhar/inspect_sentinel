# Inspect Sentinel

Monitors and control protocols that watch agents and intervene in their execution.

A **monitor** observes a step of an agent's execution and reports a suspicion score; it never acts. A **protocol** decides what happens at that step, optionally after consulting monitors, and a protocol with no monitors is a rule. Both run before a tool call executes or after its result comes back; stages around model generation are planned. The same monitor runs inside an Inspect eval and offline over recorded transcripts with Inspect Scout for validation and calibration; running it in a network proxy in front of a model API is planned.

```bash
pip install inspect-sentinel
```

It requires `inspect-ai` 0.3.278 or later.

## What a monitor is shown behind a model proxy

A sentinel server reads each request and reply in the provider's own format. What Inspect has no place for is added to the message it belongs to, each on a line of its own:

- `unrecognised input: <member>: <value>` for what a request carries, and `unrecognised output: <member>: <value>` for what a reply carries.
- `refers to stored state that isn't shown: <member>: <value>` where a request goes on from something that the provider keeps, which no monitor is shown.

A tool call whose arguments were cut off, or give a key twice, has all of their text in the argument `unparsed_arguments`.

What the lines don't do:

- **They aren't signed.** A client can write a line that looks like one of these into its own text, or a text that explains a real one away. The text that Inspect left out is still shown.
- **A name alone gets no line.** A member whose value is `null`, `[]` or `{}` is left out.
- **Some members are left out by name**, as no model reads or wrote them: ids, signatures, encrypted content, counts, a client's metadata and secrets, and the settings of how a model is run. Among them are two texts that the provider alone writes: Gemini's `modelStatus.message`, and the `message` of an error in OpenAI's `moderation`.

A monitor that asks a model with `context.host.score()` is not shown everything, by design:

- **System and developer messages** are left out, with the lines added to them, unless `StepPreprocessor(omit_system=False)` is set.
- **An image, a document and other content that isn't text** is a placeholder, such as `<document />`. `on_unrenderable="flag"` or `"raise"` refuses a step that holds one.
- **The oldest messages** are cut from a prompt that is too long for the monitor model. A line in the prompt says how many, and so does `left_out` in the observation's `metadata`. Use a monitor model whose context window is at least that of the model it watches, or refuse the step when `left_out` is set.
- **What is never cut can be too long as well.** `score()` then raises an error, and the server refuses the step. A monitor that catches that error must refuse the step itself, or it passes unjudged.
- **What was added to an old message** isn't shown under `NewSinceLastReport`, which shows only the messages after the last one that the monitor was shown.
- **A model provider's reply whose HTTP status isn't a success** goes to the client without being judged.

A proxy can also have a sentinel server judge HTTP requests that aren't model calls. A monitor sees each as a call to `http_request`, with its answer as the result ([Other HTTP Requests](docs/proxies.qmd#http)).

The package is under active design. The design documents are in [`design/`](design/); start with [`sentinel-overview.md`](design/sentinel-overview.md).

Runnable examples are in [`examples/`](examples/).

Documentation: <https://meridianlabs-ai.github.io/inspect_sentinel>.
