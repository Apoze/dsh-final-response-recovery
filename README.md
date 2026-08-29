# Final Response Recovery for DeepSeek Harness

Unofficial community plugin that makes one opt-in recovery attempt when a model returns reasoning without a visible final answer or renders a complete tool call as text.

The original turn stays unchanged. A successful recovery is recorded as a new `completed` turn, so an original `max-tokens` result remains historical rather than becoming the current outcome.

## Install from a checkout

```sh
pnpm install --frozen-lockfile
pnpm build
dsh plugin --profile <profile> add /absolute/path/to/dsh-final-response-recovery
```

Then override the bundle row in that profile's `cordis.patch.yml`:

```yaml
- id: final-response-recovery
  config:
    routes:
      - provider: your-provider
        model: your-model
```

`reasoningEffort` is optional. If set, it must be the exact `ReasoningEffortId` advertised by that route's adapter; the plugin never invents or translates provider values.

Verify the composed configuration without starting a server:

```sh
dsh --profile <profile> --dump-config
```

An empty `routes` list is the safe default and performs no recovery.

## Contract

- Matches only exact configured provider/model routes.
- Detects either non-empty reasoning without final text, or a complete `<tool_call>…</tool_call>` envelope returned as the whole visible answer.
- Queues one durable plugin `notice` in a new turn.
- Removes model tools for missing-final recovery; textual-tool-call recovery keeps native tools and never executes the original text.
- Uses only an adapter-advertised `ReasoningEffortId` when configured.
- Never retries transport failures, repeats a recovery, or permits an unbounded recovery tool loop.
- Cleans queued and active work during unload.

Tested against the published `0.1.1-rc.2` packages and the official `dsh-v0.1.2-alpha.1` source revision.

## Development

```sh
pnpm install
pnpm test
pnpm test:coverage
pnpm typecheck
pnpm build
pnpm pack:check
```

To run the compatibility smoke against a built Harness checkout:

```sh
DSH_SOURCE=/absolute/path/to/deepseek-harness pnpm test:current
```

## License

[MIT](LICENSE)
