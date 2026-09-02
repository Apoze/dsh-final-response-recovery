import assert from "node:assert/strict";
import test from "node:test";
import { Context } from "@deepseek-ai/cordis";
import AgentRegistry, { type Agent } from "@deepseek-ai/dsh-agent";
import AgentLoop from "@deepseek-ai/dsh-agent-loop";
import LlmRuntime, {
  createUserMessage,
  ToolCallId,
  LlmAdapter,
  ReasoningEffortId,
  type GenerateOptions,
  type LlmResolvedModelInfo,
  type StreamChunk,
  type UserMessage,
} from "@deepseek-ai/dsh-llm";
import * as LlmRetry from "@deepseek-ai/dsh-llm-retry";
import SessionStore, { SessionId } from "@deepseek-ai/dsh-session";
import SessionProjectionRegistry from "@deepseek-ai/dsh-session-projection";
import SystemPrompt from "@deepseek-ai/dsh-system-prompt";
import ToolRuntime, { defineContentToolFixture } from "@deepseek-ai/dsh-tools";
import { Config, apply, inject, name, type RouteConfig } from "../src/index.ts";

const ROUTE = { provider: "mock", model: "model" };
const PROMPT = "Using only the existing conversation context and tool results, return the concise final answer to the user's request. Do not redo the task, include reasoning, call tools, or invent missing information. If required information is unavailable, say so clearly.";
const TOOL_CALL_PROMPT = "Your previous tool call was returned as text and did not run. If the tool is still needed, call it through the native tool interface; otherwise return the final answer. Do not repeat tool-call markup as text.";
const LEGACY_TEXTUAL_TOOL_CALL = "<tool_call> <|im_start|>function=echo> <parameter=text>hello</parameter> </function> </tool_call>";
const MALFORMED_QWEN_TOOL_CALL = "<tool_call>\n<function=echo>\n</tool_call>parameter>\n<parameter=text>hello</parameter>\n</function>\n</tool_call>";

type ScriptEntry = StreamChunk[] | ((options: GenerateOptions) => StreamChunk[]) | "hang";

class ScriptAdapter extends LlmAdapter {
  readonly requests: GenerateOptions[] = [];
  readonly started = Promise.withResolvers<void>();

  constructor(
    private readonly script: ScriptEntry[],
    private readonly efforts = [ReasoningEffortId("off")],
  ) {
    super();
  }

  override resolveModel(provider: string, model: string): Promise<LlmResolvedModelInfo> {
    return Promise.resolve({
      provider,
      id: model,
      name: model,
      reasoning: {
        efforts: this.efforts.map(id => ({ id, name: String(id) })),
        ...(this.efforts[0] === undefined ? {} : { defaultEffort: this.efforts[0] }),
      },
    });
  }

  override async * stream(options: GenerateOptions): AsyncIterable<StreamChunk> {
    this.requests.push(options);
    this.started.resolve();
    const entry = this.script.shift();
    if (entry === undefined) throw new Error("script exhausted");
    if (entry === "hang") {
      await new Promise<void>((_resolve, reject) => {
        const abort = (): void => reject(new Error("aborted"));
        if (options.signal?.aborted === true) abort();
        else options.signal?.addEventListener("abort", abort, { once: true });
      });
      return;
    }
    for (const chunk of typeof entry === "function" ? entry(options) : entry) yield chunk;
  }
}

function reasoningResponse(reason: "stop" | "max-tokens" = "max-tokens"): StreamChunk[] {
  return [
    { type: "block-start", index: 0, blockType: "reasoning" },
    { type: "reasoning-delta", index: 0, text: "private reasoning" },
    { type: "block-end", index: 0, block: { type: "reasoning", text: "private reasoning" } },
    { type: "usage", usage: { inputTokens: 3, outputTokens: 2 } },
    { type: "finish", reason: { kind: reason } },
  ];
}

function textResponse(text = "Recovered answer", reason: "stop" | "max-tokens" = "stop"): StreamChunk[] {
  return [
    { type: "block-start", index: 0, blockType: "text" },
    { type: "text-delta", index: 0, text },
    { type: "block-end", index: 0, block: { type: "text", text } },
    { type: "usage", usage: { inputTokens: 5, outputTokens: 2 } },
    { type: "finish", reason: { kind: reason } },
  ];
}

function errorResponse(code = "TEST"): StreamChunk[] {
  return [{ type: "finish", reason: { kind: "error", failure: { code, message: "transport failed" } } }];
}

function toolCallResponse(): StreamChunk[] {
  const id = ToolCallId("call-1");
  return [
    ...reasoningResponse("stop").slice(0, -2),
    { type: "block-start", index: 1, blockType: "tool-call" },
    { type: "tool-call-delta", index: 1, id, name: "echo", argumentsDelta: "{}" },
    { type: "block-end", index: 1, block: { type: "tool-call", id, name: "echo", arguments: "{}" } },
    { type: "usage", usage: { inputTokens: 5, outputTokens: 4 } },
    { type: "finish", reason: { kind: "tool-calls" } },
  ];
}

function reasoningAndTextResponse(text = "Visible answer"): StreamChunk[] {
  return [
    ...reasoningResponse("stop").slice(0, -2),
    { type: "block-start", index: 1, blockType: "text" },
    { type: "text-delta", index: 1, text },
    { type: "block-end", index: 1, block: { type: "text", text } },
    { type: "usage", usage: { inputTokens: 5, outputTokens: 4 } },
    { type: "finish", reason: { kind: "stop" } },
  ];
}

async function coreHarness(adapter: ScriptAdapter): Promise<{ ctx: Context; agent: Agent }> {
  const ctx = new Context();
  await ctx.plugin(LlmRuntime);
  await ctx.plugin(SessionStore);
  await ctx.plugin(SessionProjectionRegistry);
  await ctx.plugin(SystemPrompt, { persona: "" });
  await ctx.plugin(ToolRuntime);
  await ctx.plugin(AgentRegistry);
  await ctx.plugin(AgentLoop, { agents: [] });
  ctx.llm.registerAdapter(["mock"], adapter);
  const agent = ctx.agentLoop.create(SessionId(`test-${crypto.randomUUID()}`), ROUTE);
  return { ctx, agent };
}

async function harness(
  adapter: ScriptAdapter,
  routes: RouteConfig[] = [ROUTE],
): Promise<{ ctx: Context; agent: Agent; recovery: Awaited<ReturnType<Context["plugin"]>> }> {
  const { ctx, agent } = await coreHarness(adapter);
  const recovery = await ctx.plugin({ name, inject, Config, apply }, { routes });
  return { ctx, agent, recovery };
}

function recoveryNotice() {
  return createUserMessage({
    content: [{ type: "text", text: PROMPT }],
    source: {
      kind: "plugin" as const,
      plugin: name,
      form: "notice" as const,
      summary: "Recovering a missing final answer",
    },
  });
}

function isRecoveryNotice(message: UserMessage): boolean {
  return message.source.kind === "plugin" && message.source.plugin === name;
}

function waitForIdle(ctx: Context, agent: Agent): Promise<void> {
  return new Promise(resolve => {
    const dispose = ctx.on("agent/status", ({ agent: subject, status }) => {
      if (subject === agent && status === "idle") {
        dispose();
        resolve();
      }
    });
  });
}

async function send(ctx: Context, agent: Agent): Promise<void> {
  const idle = waitForIdle(ctx, agent);
  agent.followup(createUserMessage({
    content: [{ type: "text", text: "Answer the question" }],
    source: { kind: "user" },
  }));
  await idle;
}

function endKinds(agent: Agent): string[] {
  return agent.session.snapshotEvents()
    .filter(event => event.type === "turn/end")
    .map(event => event.type === "turn/end" ? event.data.reason.kind : "");
}

test("recovers max-tokens into one tool-free completed turn", async () => {
  const effort = ReasoningEffortId("off");
  const adapter = new ScriptAdapter([reasoningResponse(), textResponse()], [effort]);
  const { ctx, agent } = await harness(adapter, [{ ...ROUTE, reasoningEffort: effort }]);
  let toolRuns = 0;
  ctx.tools.register(defineContentToolFixture({
    name: "should_not_run",
    description: "test tool",
    parameters: {},
    execute: async () => {
      toolRuns += 1;
      return [{ type: "text", text: "unexpected" }];
    },
  }));

  try {
    await send(ctx, agent);
    assert.equal(adapter.requests.length, 2);
    assert.equal(adapter.requests[0]?.tools?.length, 1);
    assert.deepEqual(adapter.requests[1]?.tools ?? [], []);
    assert.equal(adapter.requests[1]?.reasoningEffort, effort);
    assert.equal(toolRuns, 0);
    assert.equal(agent.ctx.tools.schemas(agent).length, 1);
    assert.deepEqual(endKinds(agent), ["max-tokens", "completed"]);
    assert.equal(agent.session.snapshotEvents().findLast(event => event.type === "turn/end")?.data.reason.kind, "completed");
    assert.equal(agent.session.snapshotEvents().filter(event => event.type === "assistant/message"
      && event.data.usage !== undefined).length, 2);

    const prompt = agent.session.snapshotEvents().find(event => event.type === "user/message"
      && event.data.source.kind === "plugin");
    assert.equal(prompt?.type === "user/message" ? prompt.data.source.kind : undefined, "plugin");
    assert.equal(prompt?.type === "user/message" && prompt.data.source.kind === "plugin"
      ? prompt.data.source.form
      : undefined, "notice");
    assert.equal(prompt?.type === "user/message" && prompt.data.content[0]?.type === "text"
      ? prompt.data.content[0].text
      : undefined, PROMPT);
    assert.equal(adapter.requests[1]?.messages.some(message => message.role === "assistant"
      && message.content.some(block => block.type === "reasoning")), true);
    const headers = agent.session.snapshotEvents().filter(event => event.type === "request/header");
    assert.equal(headers.length, 2);
    assert.equal(headers[1]?.type === "request/header" ? headers[1].data.header.tools : undefined, undefined);
    assert.equal(headers[1]?.type === "request/header"
      ? headers[1].data.header.config.reasoningEffort
      : undefined, effort);
  } finally {
    await ctx.fiber.dispose();
  }
});

test("also recovers a stop response containing reasoning only", async () => {
  const adapter = new ScriptAdapter([reasoningResponse("stop"), textResponse()]);
  const { ctx, agent } = await harness(adapter);
  try {
    await send(ctx, agent);
    assert.equal(adapter.requests.length, 2);
    assert.deepEqual(endKinds(agent), ["completed", "completed"]);
  } finally {
    await ctx.fiber.dispose();
  }
});

test("recovers again after a queued turn bypasses idle", async () => {
  let agent: Agent | undefined;
  const adapter = new ScriptAdapter([
    reasoningResponse("stop"),
    () => {
      agent?.followup(createUserMessage({ content: [{ type: "text", text: "queued intent" }], source: { kind: "user" } }));
      return textResponse("First recovery");
    },
    reasoningResponse("stop"),
    textResponse("Second recovery"),
  ]);
  const result = await harness(adapter);
  agent = result.agent;
  result.ctx.tools.register(defineContentToolFixture({
    name: "echo",
    description: "test tool",
    parameters: {},
    execute: async () => [{ type: "text", text: "unused" }],
  }));
  try {
    await send(result.ctx, agent);
    assert.equal(adapter.requests.length, 4);
    assert.deepEqual(adapter.requests.map(request => request.tools?.map(tool => tool.name) ?? []), [
      ["echo"],
      [],
      ["echo"],
      [],
    ]);
    assert.equal(agent.session.snapshotEvents().filter(event => event.type === "user/message"
      && event.data.source.kind === "plugin").length, 2);
  } finally {
    await result.ctx.fiber.dispose();
  }
});

test("recovers a malformed Qwen tool call through native tools once", async () => {
  const adapter = new ScriptAdapter([
    reasoningAndTextResponse(`Progress update before the call.\n\n${MALFORMED_QWEN_TOOL_CALL}`),
    toolCallResponse(),
    textResponse("Tool path complete"),
  ]);
  const { ctx, agent } = await harness(adapter);
  let toolRuns = 0;
  ctx.tools.register(defineContentToolFixture({
    name: "echo",
    description: "echo",
    parameters: {},
    execute: async () => {
      toolRuns += 1;
      return [{ type: "text", text: "echoed" }];
    },
  }));
  try {
    await send(ctx, agent);
    assert.equal(adapter.requests.length, 3);
    assert.equal(adapter.requests[1]?.tools?.some(tool => tool.name === "echo"), true);
    assert.equal(adapter.requests[2]?.tools?.some(tool => tool.name === "echo"), true);
    assert.equal(toolRuns, 1);
    assert.deepEqual(endKinds(agent), ["completed", "completed"]);
    const notice = agent.session.snapshotEvents().find(event => event.type === "user/message"
      && event.data.source.kind === "plugin"
      && event.data.source.plugin === name);
    assert.equal(notice?.type === "user/message" && notice.data.content[0]?.type === "text"
      ? notice.data.content[0].text
      : undefined, TOOL_CALL_PROMPT);
  } finally {
    await ctx.fiber.dispose();
  }
});

test("does not loop when a textual tool call repeats", async () => {
  const adapter = new ScriptAdapter([
    reasoningAndTextResponse(LEGACY_TEXTUAL_TOOL_CALL),
    reasoningAndTextResponse(LEGACY_TEXTUAL_TOOL_CALL),
  ]);
  const { ctx, agent } = await harness(adapter);
  try {
    await send(ctx, agent);
    assert.equal(adapter.requests.length, 2);
    assert.deepEqual(endKinds(agent), ["completed", "aborted"]);
  } finally {
    await ctx.fiber.dispose();
  }
});

test("rejects a max-tokens recovery even when it contains text", async () => {
  const adapter = new ScriptAdapter([reasoningResponse(), textResponse("Truncated answer", "max-tokens")]);
  const { ctx, agent } = await harness(adapter);
  try {
    await send(ctx, agent);
    assert.equal(adapter.requests.length, 2);
    assert.deepEqual(endKinds(agent), ["max-tokens", "aborted"]);
    const last = agent.session.snapshotEvents().findLast(event => event.type === "turn/end");
    assert.deepEqual(last?.type === "turn/end" ? last.data.reason : undefined, {
      kind: "aborted",
      reason: { kind: "hook", reason: "final-response-recovery:incomplete-response" },
    });
  } finally {
    await ctx.fiber.dispose();
  }
});

test("keeps tools suppressed and rejects a later hook's extra recovery step", async () => {
  const adapter = new ScriptAdapter([reasoningResponse(), textResponse()]);
  const { ctx, agent } = await harness(adapter);
  let toolRuns = 0;
  ctx.tools.register(defineContentToolFixture({
    name: "echo",
    description: "test tool",
    parameters: {},
    execute: async () => {
      toolRuns += 1;
      return [{ type: "text", text: "unexpected" }];
    },
  }));
  let steered = false;
  ctx.on("agent/turn-stopping", ({ agent: subject }) => {
    if (subject !== agent || steered || adapter.requests.length !== 2) return;
    steered = true;
    agent.steer(createUserMessage({
      content: [{ type: "text", text: "later hook" }],
      source: { kind: "plugin", plugin: "later-hook", form: "notice", summary: "later hook" },
    }));
  });

  try {
    await send(ctx, agent);
    assert.equal(adapter.requests.length, 2);
    assert.deepEqual(adapter.requests.map(request => request.tools?.map(tool => tool.name) ?? []), [["echo"], []]);
    assert.equal(toolRuns, 0);
    assert.deepEqual(endKinds(agent), ["max-tokens", "aborted"]);
    const last = agent.session.snapshotEvents().findLast(event => event.type === "turn/end");
    assert.deepEqual(last?.type === "turn/end" ? last.data.reason : undefined, {
      kind: "aborted",
      reason: { kind: "hook", reason: "final-response-recovery:extra-request" },
    });
  } finally {
    await ctx.fiber.dispose();
  }
});

test("does not recover responses that already contain final text", async () => {
  for (const response of [
    textResponse(),
    reasoningAndTextResponse(),
    reasoningAndTextResponse("Example: <tool_call>not an actual call</tool_call>"),
    textResponse(`Example: ${LEGACY_TEXTUAL_TOOL_CALL}`),
    textResponse("<tool_call>not an actual call</tool_call>"),
  ]) {
    const adapter = new ScriptAdapter([response]);
    const { ctx, agent } = await harness(adapter);
    try {
      await send(ctx, agent);
      assert.equal(adapter.requests.length, 1);
      assert.deepEqual(endKinds(agent), ["completed"]);
    } finally {
      await ctx.fiber.dispose();
    }
  }
});

test("does not recover a reasoning response that invokes a tool", async () => {
  const adapter = new ScriptAdapter([toolCallResponse(), textResponse("tool path complete")]);
  const { ctx, agent } = await harness(adapter);
  ctx.tools.register(defineContentToolFixture({
    name: "echo",
    description: "echo",
    parameters: {},
    execute: async () => [{ type: "text", text: "echoed" }],
  }));
  try {
    await send(ctx, agent);
    assert.equal(adapter.requests.length, 2);
    assert.equal(agent.session.snapshotEvents().some(event => event.type === "tool/call"), true);
    assert.equal(agent.session.snapshotEvents().some(event => event.type === "user/message"
      && event.data.source.kind === "plugin"), false);
  } finally {
    await ctx.fiber.dispose();
  }
});

test("does not recover a failed reasoning response", async () => {
  const adapter = new ScriptAdapter([[...reasoningResponse().slice(0, -2), ...errorResponse()]]);
  const { ctx, agent } = await harness(adapter);
  try {
    await send(ctx, agent);
    assert.equal(adapter.requests.length, 1);
    assert.deepEqual(endKinds(agent), ["error"]);
  } finally {
    await ctx.fiber.dispose();
  }
});

test("is opt-in per exact provider/model route", async () => {
  const adapter = new ScriptAdapter([reasoningResponse()]);
  const { ctx, agent } = await harness(adapter, []);
  try {
    await send(ctx, agent);
    assert.equal(adapter.requests.length, 1);
    assert.deepEqual(endKinds(agent), ["max-tokens"]);
  } finally {
    await ctx.fiber.dispose();
  }
});

test("skips recovery when the configured effort is not advertised", async () => {
  const adapter = new ScriptAdapter([reasoningResponse()], [ReasoningEffortId("off")]);
  const { ctx, agent } = await harness(adapter, [{ ...ROUTE, reasoningEffort: ReasoningEffortId("low") }]);
  try {
    await send(ctx, agent);
    assert.equal(adapter.requests.length, 1);
    assert.deepEqual(endKinds(agent), ["max-tokens"]);
  } finally {
    await ctx.fiber.dispose();
  }
});

test("hides an agent-scoped tool during recovery and restores it afterward", async () => {
  const adapter = new ScriptAdapter([reasoningResponse(), textResponse()]);
  const { ctx, agent } = await harness(adapter);
  agent.ctx.tools.register(defineContentToolFixture({
    name: "scoped",
    description: "agent-scoped tool",
    parameters: {},
    execute: async () => [{ type: "text", text: "unused" }],
  }));
  try {
    await send(ctx, agent);
    assert.equal(adapter.requests.length, 2);
    assert.deepEqual(adapter.requests.map(request => request.tools?.map(tool => tool.name) ?? []), [["scoped"], []]);
    assert.equal(agent.ctx.tools.schemas(agent).length, 1);
    assert.deepEqual(endKinds(agent), ["max-tokens", "completed"]);
  } finally {
    await ctx.fiber.dispose();
  }
});

test("blocks an hallucinated agent-scoped tool during recovery", async () => {
  const adapter = new ScriptAdapter([reasoningResponse(), toolCallResponse()]);
  const { ctx, agent } = await harness(adapter);
  let toolRuns = 0;
  agent.ctx.tools.register(defineContentToolFixture({
    name: "echo",
    description: "agent-scoped tool",
    parameters: {},
    execute: async () => {
      toolRuns += 1;
      return [{ type: "text", text: "unexpected" }];
    },
  }));
  try {
    await send(ctx, agent);
    assert.equal(adapter.requests.length, 2);
    assert.deepEqual(adapter.requests[1]?.tools ?? [], []);
    assert.equal(toolRuns, 0);
    assert.deepEqual(endKinds(agent), ["max-tokens", "aborted"]);
    const last = agent.session.snapshotEvents().findLast(event => event.type === "turn/end");
    assert.deepEqual(last?.type === "turn/end" ? last.data.reason : undefined, {
      kind: "aborted",
      reason: { kind: "hook", reason: "final-response-recovery:tools-present" },
    });
  } finally {
    await ctx.fiber.dispose();
  }
});

test("allows only one recovery attempt", async () => {
  const adapter = new ScriptAdapter([reasoningResponse(), reasoningResponse()]);
  const { ctx, agent } = await harness(adapter);
  try {
    await send(ctx, agent);
    assert.equal(adapter.requests.length, 2);
    assert.deepEqual(endKinds(agent), ["max-tokens", "aborted"]);
    const last = agent.session.snapshotEvents().findLast(event => event.type === "turn/end");
    assert.deepEqual(last?.type === "turn/end" ? last.data.reason : undefined, {
      kind: "aborted",
      reason: { kind: "hook", reason: "final-response-recovery:incomplete-response" },
    });
  } finally {
    await ctx.fiber.dispose();
  }
});

test("cleans up after a recovery transport error", async () => {
  const adapter = new ScriptAdapter([reasoningResponse(), errorResponse()]);
  const { ctx, agent } = await harness(adapter);
  try {
    await send(ctx, agent);
    assert.equal(adapter.requests.length, 2);
    assert.deepEqual(endKinds(agent), ["max-tokens", "error"]);
    assert.equal(agent.ctx.tools.schemas(agent).length, 0);
  } finally {
    await ctx.fiber.dispose();
  }
});

test("prevents the official retry plugin from making a third request", async () => {
  const adapter = new ScriptAdapter([reasoningResponse(), errorResponse("TRANSPORT")]);
  const { ctx, agent } = await coreHarness(adapter);
  await ctx.plugin(LlmRetry, {});
  const recovery = await ctx.plugin({ name, inject, Config, apply }, { routes: [ROUTE] });
  try {
    await send(ctx, agent);
    assert.equal(adapter.requests.length, 2);
    assert.deepEqual(endKinds(agent), ["max-tokens", "error"]);
    assert.equal(agent.session.snapshotEvents().some(event => event.type === "llm/retry"), false);
  } finally {
    await recovery.dispose();
    await ctx.fiber.dispose();
  }
});

test("preserves an explicit user cancellation during recovery", async () => {
  const adapter = new ScriptAdapter([reasoningResponse(), "hang"]);
  const { ctx, agent } = await harness(adapter);
  const idle = waitForIdle(ctx, agent);
  agent.followup(createUserMessage({ content: [{ type: "text", text: "start" }], source: { kind: "user" } }));
  while (adapter.requests.length < 2) await new Promise(resolve => setImmediate(resolve));
  agent.cancel({ kind: "user" }, { keepInbox: true });
  await idle;
  try {
    assert.deepEqual(endKinds(agent), ["max-tokens", "aborted"]);
    const last = agent.session.snapshotEvents().findLast(event => event.type === "turn/end");
    assert.deepEqual(last?.type === "turn/end" ? last.data.reason : undefined, {
      kind: "aborted",
      reason: { kind: "user" },
    });
  } finally {
    await ctx.fiber.dispose();
  }
});

test("removes a queued recovery when cancellation wins before it is claimed", async () => {
  const adapter = new ScriptAdapter([reasoningResponse(), textResponse("later intent")]);
  const { ctx, agent } = await harness(adapter);
  ctx.on("agent/turn-stopping", ({ agent: subject }) => {
    if (subject === agent && agent.inbox.nextTurn.some(isRecoveryNotice)) {
      agent.cancel({ kind: "user" }, { keepInbox: true });
    }
  });
  try {
    await send(ctx, agent);
    assert.equal(adapter.requests.length, 1);
    assert.equal(agent.inbox.nextTurn.some(isRecoveryNotice), false);

    const idle = waitForIdle(ctx, agent);
    agent.followup(createUserMessage({ content: [{ type: "text", text: "later" }], source: { kind: "user" } }));
    await idle;
    assert.equal(adapter.requests.length, 2);
    assert.equal(agent.session.snapshotEvents().filter(event => event.type === "user/message"
      && event.data.source.kind === "plugin").length, 0);
  } finally {
    await ctx.fiber.dispose();
  }
});

test("does not overtake an already queued follow-up", async () => {
  let agent: Agent | undefined;
  const adapter = new ScriptAdapter([
    () => {
      agent?.followup(createUserMessage({ content: [{ type: "text", text: "new user intent" }], source: { kind: "user" } }));
      return reasoningResponse();
    },
    textResponse("new intent answer"),
  ]);
  const harnessResult = await harness(adapter);
  agent = harnessResult.agent;
  try {
    await send(harnessResult.ctx, agent);
    assert.equal(adapter.requests.length, 2);
    const pluginPrompts = agent.session.snapshotEvents().filter(event => event.type === "user/message"
      && event.data.source.kind === "plugin");
    assert.equal(pluginPrompts.length, 0);
  } finally {
    await harnessResult.ctx.fiber.dispose();
  }
});

test("restores one durable queued attempt without duplicating it", async () => {
  const adapter = new ScriptAdapter([
    textResponse("initial"),
    textResponse("resumed recovery"),
    textResponse("later intent"),
  ]);
  const { ctx, agent } = await coreHarness(adapter);
  await send(ctx, agent);
  agent.inbox.append("next-turn", recoveryNotice());
  agent.inbox.append("next-turn", recoveryNotice());
  const recovery = await ctx.plugin({ name, inject, Config, apply }, { routes: [ROUTE] });
  try {
    assert.equal(agent.inbox.nextTurn.length, 1);
    const idle = waitForIdle(ctx, agent);
    agent.followup(createUserMessage({ content: [{ type: "text", text: "later intent" }], source: { kind: "user" } }));
    await idle;
    assert.equal(adapter.requests.length, 3);
    assert.equal(agent.session.snapshotEvents().filter(event => event.type === "user/message"
      && event.data.source.kind === "plugin").length, 1);
    assert.deepEqual(endKinds(agent), ["completed", "completed", "completed"]);
  } finally {
    await recovery.dispose();
    await ctx.fiber.dispose();
  }
});

test("removes a restored attempt when its route is no longer enabled", async () => {
  const adapter = new ScriptAdapter([textResponse("initial")]);
  const { ctx, agent } = await coreHarness(adapter);
  await send(ctx, agent);
  agent.inbox.append("next-turn", recoveryNotice());
  const recovery = await ctx.plugin({ name, inject, Config, apply }, { routes: [] });
  try {
    assert.equal(agent.inbox.nextTurn.length, 0);
  } finally {
    await recovery.dispose();
    await ctx.fiber.dispose();
  }
});

test("removes a restored attempt when no request route exists yet", async () => {
  const adapter = new ScriptAdapter([]);
  const { ctx, agent } = await coreHarness(adapter);
  agent.inbox.append("next-turn", recoveryNotice());
  const recovery = await ctx.plugin({ name, inject, Config, apply }, { routes: [ROUTE] });
  try {
    assert.equal(agent.inbox.nextTurn.length, 0);
  } finally {
    await recovery.dispose();
    await ctx.fiber.dispose();
  }
});

test("ignores an unrecognized plugin notice during restore", async () => {
  const adapter = new ScriptAdapter([]);
  const { ctx, agent } = await coreHarness(adapter);
  const notice = createUserMessage({
    content: [{ type: "text", text: "unrecognized recovery notice" }],
    source: { kind: "plugin", plugin: name, form: "notice", summary: "unknown" },
  });
  agent.inbox.append("next-turn", notice);
  const recovery = await ctx.plugin({ name, inject, Config, apply }, { routes: [ROUTE] });
  try {
    assert.equal(agent.inbox.nextTurn.some(message => message.id === notice.id), true);
  } finally {
    await recovery.dispose();
    await ctx.fiber.dispose();
  }
});

test("teardown removes a recovery that is still queued", async () => {
  const adapter = new ScriptAdapter([textResponse("initial")]);
  const { ctx, agent } = await coreHarness(adapter);
  await send(ctx, agent);
  agent.inbox.append("next-turn", recoveryNotice());
  const recovery = await ctx.plugin({ name, inject, Config, apply }, { routes: [ROUTE] });
  assert.equal(agent.inbox.nextTurn.length, 1);
  await recovery.dispose();
  assert.equal(agent.inbox.nextTurn.length, 0);
  await ctx.fiber.dispose();
});

test("also hides a scoped tool registered after recovery admission", async () => {
  const adapter = new ScriptAdapter([reasoningResponse(), textResponse()]);
  const { ctx, agent } = await harness(adapter);
  let installed = false;
  ctx.on("agent/inbox/claimed", ({ agent: subject, message }) => {
    if (subject !== agent || message.source.kind !== "plugin" || installed) return;
    installed = true;
    agent.ctx.tools.register(defineContentToolFixture({
      name: "late_scoped",
      description: "late scoped tool",
      parameters: {},
      execute: async () => [{ type: "text", text: "unused" }],
    }));
  });
  try {
    await send(ctx, agent);
    assert.equal(adapter.requests.length, 2);
    assert.deepEqual(adapter.requests[1]?.tools ?? [], []);
    assert.equal(agent.ctx.tools.schemas(agent).length, 1);
    assert.deepEqual(endKinds(agent), ["max-tokens", "completed"]);
  } finally {
    await ctx.fiber.dispose();
  }
});

test("fails closed if a later assembly listener restores tools", async () => {
  const adapter = new ScriptAdapter([reasoningResponse()]);
  const { ctx, agent } = await harness(adapter);
  ctx.tools.register(defineContentToolFixture({
    name: "echo",
    description: "test tool",
    parameters: {},
    execute: async () => [{ type: "text", text: "unused" }],
  }));
  ctx.on("agent/inbox/claimed", ({ agent: subject, message }) => {
    if (subject !== agent || message.source.kind !== "plugin") return;
    agent.ctx.on("system-prompt/assemble", async (_assembly, _context, next) => {
      const assembly = await next();
      return { ...assembly, tools: agent.ctx.tools.schemas(agent) };
    }, { prepend: true });
  });
  try {
    await send(ctx, agent);
    assert.equal(adapter.requests.length, 1);
    assert.deepEqual(endKinds(agent), ["max-tokens", "aborted"]);
    const last = agent.session.snapshotEvents().findLast(event => event.type === "turn/end");
    assert.deepEqual(last?.type === "turn/end" ? last.data.reason : undefined, {
      kind: "aborted",
      reason: { kind: "hook", reason: "final-response-recovery:tools-present" },
    });
  } finally {
    await ctx.fiber.dispose();
  }
});

test("rejects duplicate exact-route configuration", async () => {
  const ctx = new Context();
  await ctx.plugin(LlmRuntime);
  await ctx.plugin(SessionStore);
  await ctx.plugin(SystemPrompt, { persona: "" });
  await ctx.plugin(ToolRuntime);
  await ctx.plugin(AgentRegistry);
  await assert.rejects(
    Promise.resolve(ctx.plugin({ name, inject, Config, apply }, { routes: [ROUTE, ROUTE] })),
    /duplicate recovery route mock\/model/,
  );
  await ctx.fiber.dispose();
});

test("teardown cancels and drains an active recovery", async () => {
  const adapter = new ScriptAdapter([reasoningResponse(), "hang"]);
  const { ctx, agent, recovery } = await harness(adapter);
  const idle = waitForIdle(ctx, agent);
  agent.followup(createUserMessage({ content: [{ type: "text", text: "start" }], source: { kind: "user" } }));
  while (adapter.requests.length < 2) await new Promise(resolve => setImmediate(resolve));
  await recovery.dispose();
  await idle;
  assert.equal(agent.status, "idle");
  assert.deepEqual(endKinds(agent), ["max-tokens", "aborted"]);
  await ctx.fiber.dispose();
});
