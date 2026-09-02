import assert from "node:assert/strict";
import { join } from "node:path";
import { pathToFileURL } from "node:url";
import * as RecoveryPlugin from "../lib/index.js";

const source = process.env.DSH_SOURCE;
if (!source) throw new Error("DSH_SOURCE must point to a built DeepSeek Harness checkout");
const load = path => import(pathToFileURL(join(source, path, "lib/index.js")).href);

const [cordis, llm, session, sessionProjection, systemPrompt, tools, agents, agentLoop] = await Promise.all([
  load("vendor/cordis"),
  load("packages/llm/llm"),
  load("packages/core/session"),
  load("packages/session/session-projection"),
  load("packages/core/system-prompt"),
  load("packages/core/tools"),
  load("packages/core/agent"),
  load("packages/core/agent-loop"),
]);

class Adapter extends llm.LlmAdapter {
  requests = [];

  resolveModel(provider, model) {
    return Promise.resolve({ provider, id: model, name: model });
  }

  async * stream(options) {
    this.requests.push(options);
    if (this.requests.length === 1) {
      yield { type: "block-start", index: 0, blockType: "reasoning" };
      yield { type: "reasoning-delta", index: 0, text: "reasoning" };
      yield { type: "block-end", index: 0, block: { type: "reasoning", text: "reasoning" } };
      yield { type: "finish", reason: { kind: "max-tokens" } };
      return;
    }
    yield { type: "block-start", index: 0, blockType: "text" };
    yield { type: "text-delta", index: 0, text: "Recovered answer" };
    yield { type: "block-end", index: 0, block: { type: "text", text: "Recovered answer" } };
    yield { type: "finish", reason: { kind: "stop" } };
  }
}

const ctx = new cordis.Context();
const adapter = new Adapter();
await ctx.plugin(llm.default);
await ctx.plugin(session.default);
await ctx.plugin(sessionProjection.default);
await ctx.plugin(systemPrompt.default, { persona: "" });
await ctx.plugin(tools.default);
await ctx.plugin(agents.default);
await ctx.plugin(agentLoop.default, { agents: [] });
ctx.llm.registerAdapter(["mock"], adapter);
await ctx.plugin(RecoveryPlugin, { routes: [{ provider: "mock", model: "model" }] });
const agent = ctx.agentLoop.create(session.SessionId("final-response-recovery-current"), {
  provider: "mock",
  model: "model",
});
const idle = new Promise(resolve => {
  const dispose = ctx.on("agent/status", ({ agent: subject, status }) => {
    if (subject === agent && status === "idle") {
      dispose();
      resolve();
    }
  });
});
agent.followup(llm.createUserMessage({ content: [{ type: "text", text: "answer" }], source: { kind: "user" } }));
await idle;

assert.deepEqual(
  agent.session.snapshotEvents().filter(event => event.type === "turn/end").map(event => event.data.reason.kind),
  ["max-tokens", "completed"],
);
assert.equal(adapter.requests.length, 2);
assert.deepEqual(adapter.requests[1].tools ?? [], []);
assert.equal(agent.session.snapshotEvents().findLast(event => event.type === "assistant/message")
  .data.message.content.some(block => block.type === "text" && block.text === "Recovered answer"), true);
await ctx.fiber.dispose();
