import type { Context } from "@deepseek-ai/cordis";
import type { Agent } from "@deepseek-ai/dsh-agent";
import {
  createUserMessage,
  type LlmCallConfig,
  type ReasoningEffortId,
} from "@deepseek-ai/dsh-llm";
import type {} from "@deepseek-ai/dsh-system-prompt";
import type {} from "@deepseek-ai/dsh-tools";
import z from "@deepseek-ai/schemastery";

export const name = "final-response-recovery";
export const inject = ["agents", "llm", "systemPrompt", "tools"];

const RECOVERY_PROMPT = "Using only the existing conversation context and tool results, return the concise final answer to the user's request. Do not redo the task, include reasoning, call tools, or invent missing information. If required information is unavailable, say so clearly.";
const RECOVERY_SUMMARY = "Recovering a missing final answer";
const TOOL_CALL_RECOVERY_PROMPT = "Your previous tool call was returned as text and did not run. If the tool is still needed, call it through the native tool interface; otherwise return the final answer. Do not repeat tool-call markup as text.";
const TOOL_CALL_RECOVERY_SUMMARY = "Recovering a textual tool call";
const INCOMPLETE_RESPONSE = "final-response-recovery:incomplete-response";
const EXTRA_REQUEST = "final-response-recovery:extra-request";
const TOOLS_PRESENT = "final-response-recovery:tools-present";

export interface RouteConfig {
  provider: string;
  model: string;
  reasoningEffort?: ReasoningEffortId;
}

export interface Config {
  routes: RouteConfig[];
}

const routeSchema = z.object({
  provider: z.string().required(),
  model: z.string().required(),
  reasoningEffort: z.string().min(1) as z<ReasoningEffortId>,
}) as z<RouteConfig>;

export const Config: z<Config> = z.object({
  routes: z.array(routeSchema).default([]),
});

type RecoveryKind = "final" | "tool-call";
type RecoveryMessage = ReturnType<typeof recoveryMessage>;

interface RecoveryState {
  kind: RecoveryKind;
  route: RouteConfig;
  message: RecoveryMessage;
  phase: "queued" | "active";
  turn?: number;
  requestCount: number;
  effortResolved: boolean;
  effort?: ReasoningEffortId;
  liftTools?: () => void;
}

function routeKey(provider: string, model: string): string {
  return `${provider}\0${model}`;
}

function recoveryMessage(kind: RecoveryKind): ReturnType<typeof createUserMessage> {
  return createUserMessage({
    content: [{ type: "text", text: kind === "final" ? RECOVERY_PROMPT : TOOL_CALL_RECOVERY_PROMPT }],
    source: {
      kind: "plugin",
      plugin: name,
      form: "notice",
      summary: kind === "final" ? RECOVERY_SUMMARY : TOOL_CALL_RECOVERY_SUMMARY,
    },
  });
}

function recoveryKind(message: RecoveryMessage): RecoveryKind | undefined {
  if (message.source.kind !== "plugin"
    || message.source.plugin !== name
    || message.source.form !== "notice"
    || message.content.length !== 1
    || message.content[0]?.type !== "text") return undefined;
  if (message.content[0].text === RECOVERY_PROMPT) return "final";
  if (message.content[0].text === TOOL_CALL_RECOVERY_PROMPT) return "tool-call";
  return undefined;
}

function isRecoveryMessage(message: RecoveryMessage): boolean {
  return recoveryKind(message) !== undefined;
}

function responseFor(agent: Agent, turn: number) {
  return agent.session.snapshotEvents().findLast(event =>
    event.type === "assistant/message"
    && event.data.turn === turn
    && event.data.interrupted !== true,
  );
}

function finishReasonFor(agent: Agent, turn: number, step: number) {
  const finish = agent.session.snapshotEvents().findLast(event =>
    event.type === "assistant/chunk"
    && event.data.turn === turn
    && event.data.step === step
    && event.data.chunk.type === "finish",
  );
  return finish?.type === "assistant/chunk" && finish.data.chunk.type === "finish"
    ? finish.data.chunk.reason.kind
    : undefined;
}

function isReasoningOnly(agent: Agent, turn: number): boolean {
  const response = responseFor(agent, turn);
  if (response?.type !== "assistant/message") return false;
  const { content } = response.data.message;
  if (!content.some(block => block.type === "reasoning" && block.text.trim() !== "")) return false;
  if (content.some(block => block.type === "text" && block.text.trim() !== "")) return false;
  if (content.some(block => block.type !== "text" && block.type !== "reasoning")) return false;
  const reason = finishReasonFor(agent, turn, response.data.step);
  return reason === "stop" || reason === "max-tokens";
}

function isTextualToolCall(agent: Agent, turn: number): boolean {
  const response = responseFor(agent, turn);
  if (response?.type !== "assistant/message") return false;
  const text = response.data.message.content.filter(block => block.type === "text" && block.text.trim() !== "");
  if (text.length !== 1 || response.data.message.content.some(block => block.type !== "text" && block.type !== "reasoning")) return false;
  const block = text[0];
  if (block?.type !== "text") return false;
  const value = block.text.trim();
  const prefixedStart = value.indexOf("\n<tool_call>");
  const start = value.startsWith("<tool_call>") ? 0 : prefixedStart < 0 ? -1 : prefixedStart + 1;
  if (start < 0) return false;
  const toolCall = value.slice(start);
  return toolCall.endsWith("</tool_call>")
    && (toolCall.includes("<function=") || toolCall.includes("<|im_start|>function="))
    && toolCall.includes("<parameter=")
    && toolCall.includes("</parameter>")
    && toolCall.includes("</function>")
    && finishReasonFor(agent, turn, response.data.step) === "stop";
}

function hasCompletedFinalText(agent: Agent, turn: number): boolean {
  const response = responseFor(agent, turn);
  if (response?.type !== "assistant/message"
    || !response.data.message.content.some(block => block.type === "text" && block.text.trim() !== "")) return false;
  return finishReasonFor(agent, turn, response.data.step) === "stop";
}

function suppressTools(agent: Agent): () => void {
  const disposers: (() => void)[] = [];
  try {
    disposers.push(agent.ctx.on("system-prompt/assemble", async (_assembly, _context, next) => {
      const assembly = await next();
      return { ...assembly, tools: [] };
    }, { prepend: true }));
    disposers.push(agent.ctx.tools.guard(() => {
      agent.cancel({ kind: "hook", reason: TOOLS_PRESENT }, { keepInbox: true });
      return "tools are disabled during final response recovery";
    }));
    return () => {
      for (const dispose of disposers.reverse()) dispose();
    };
  } catch (error) {
    for (const dispose of disposers.reverse()) dispose();
    throw error;
  }
}

async function configuredEffort(
  ctx: Context,
  route: RouteConfig,
  signal: AbortSignal,
): Promise<ReasoningEffortId | undefined> {
  if (route.reasoningEffort === undefined) return undefined;
  const info = await ctx.llm.resolveModelInfo(route.provider, route.model, signal);
  const supported = info.reasoning?.efforts.find(effort => effort.id === route.reasoningEffort);
  if (supported === undefined) {
    throw new Error(`route ${route.provider}/${route.model} does not advertise reasoning effort ${String(route.reasoningEffort)}`);
  }
  return supported.id;
}

export function apply(ctx: Context, config: Config): void {
  const routes = new Map<string, RouteConfig>();
  for (const route of config.routes) {
    const key = routeKey(route.provider, route.model);
    if (routes.has(key)) throw new Error(`duplicate recovery route ${route.provider}/${route.model}`);
    routes.set(key, route);
  }

  const states = new Map<Agent, RecoveryState>();

  const finish = (agent: Agent): void => {
    const state = states.get(agent);
    if (state === undefined) return;
    states.delete(agent);
    if (state.phase === "queued") agent.inbox.remove(state.message.id);
    state.liftTools?.();
  };

  const restore = (agent: Agent): void => {
    const pending = agent.inbox.nextTurn.filter(isRecoveryMessage);
    if (pending.length === 0) return;
    const header = agent.session.requestHeader();
    const route = header === undefined
      ? undefined
      : routes.get(routeKey(header.config.provider, header.config.model));
    if (route === undefined) {
      for (const message of pending) agent.inbox.remove(message.id);
      return;
    }
    const [message, ...duplicates] = pending;
    for (const duplicate of duplicates) agent.inbox.remove(duplicate.id);
    if (message !== undefined) {
      const kind = recoveryKind(message);
      if (kind !== undefined) states.set(agent, { kind, route, message, phase: "queued", requestCount: 0, effortResolved: false });
    }
  };

  ctx.on("agent/session-start", ({ agent }) => { restore(agent); });
  for (const agent of ctx.agents.list()) restore(agent);

  ctx.on("agent/inbox/claimed", ({ agent, message, turn }) => {
    const state = states.get(agent);
    if (state === undefined || state.message.id !== message.id) return;
    state.phase = "active";
    state.turn = turn;
    if (state.kind !== "final") return;
    try {
      state.liftTools = suppressTools(agent);
    } catch (error) {
      ctx.logger.warn(`final-response-recovery: refusing recovery because tools cannot be suppressed: ${String(error)}`);
      agent.cancel({ kind: "hook", reason: TOOLS_PRESENT }, { keepInbox: true });
      finish(agent);
    }
  });

  ctx.on("agent/request", async ({ agent, turn, signal }, next): Promise<LlmCallConfig> => {
    const pending = states.get(agent);
    if (pending?.phase === "active"
      && pending.turn === turn
      && pending.requestCount >= (pending.kind === "final" ? 1 : 2)) {
      agent.cancel({ kind: "hook", reason: EXTRA_REQUEST });
      throw new Error("final response recovery exceeded its model request limit");
    }
    const resolved = await next();
    const state = states.get(agent);
    if (state === undefined || state.phase !== "active" || state.turn !== turn) return resolved;
    state.requestCount += 1;
    if (resolved.provider !== state.route.provider || resolved.model !== state.route.model) {
      throw new Error("model route changed before final response recovery");
    }
    if (!state.effortResolved) {
      const effort = await configuredEffort(ctx, state.route, signal);
      if (effort !== undefined) state.effort = effort;
      state.effortResolved = true;
    }
    return state.effort === undefined ? resolved : { ...resolved, reasoningEffort: state.effort };
  });

  ctx.on("agent/request-error", async ({ agent, turn }, next) => {
    const state = states.get(agent);
    if (state?.phase === "active" && state.turn === turn) return undefined;
    return next();
  }, { prepend: true });

  ctx.on("llm/stream", (options, next) => {
    const state = [...states.entries()].find(([agent, candidate]) =>
      candidate.kind === "final" && candidate.phase === "active" && agent.session.id === options.sessionId,
    );
    if (state !== undefined && (options.tools?.length ?? 0) !== 0) {
      state[0].cancel({ kind: "hook", reason: TOOLS_PRESENT }, { keepInbox: true });
      throw new Error("final response recovery request still contains tools");
    }
    return next();
  });

  ctx.on("agent/turn-stopping", async ({ agent, turn, signal }): Promise<void> => {
    const state = states.get(agent);
    if (state?.phase === "active") {
      if (state.turn !== turn) return;
      if (isTextualToolCall(agent, turn) || !hasCompletedFinalText(agent, turn)) {
        agent.cancel({ kind: "hook", reason: INCOMPLETE_RESPONSE }, { keepInbox: true });
      }
      return;
    }
    if (state !== undefined) return;
    const kind: RecoveryKind | undefined = isReasoningOnly(agent, turn)
      ? "final"
      : isTextualToolCall(agent, turn) ? "tool-call" : undefined;
    if (kind === undefined) return;
    if (agent.inbox.nextTurn.length !== 0) {
      ctx.logger.warn("final-response-recovery: skipped because another follow-up is already queued");
      return;
    }
    const header = agent.session.requestHeader();
    if (header === undefined) return;
    const route = routes.get(routeKey(header.config.provider, header.config.model));
    if (route === undefined) return;

    let effort: ReasoningEffortId | undefined;
    try {
      effort = await configuredEffort(ctx, route, signal);
      signal.throwIfAborted();
    } catch (error) {
      ctx.logger.warn(`final-response-recovery: skipped: ${String(error)}`);
      return;
    }

    const message = recoveryMessage(kind);
    const recovery: RecoveryState = {
      kind,
      route,
      message,
      phase: "queued",
      requestCount: 0,
      effortResolved: true,
      ...(effort === undefined ? {} : { effort }),
    };
    states.set(agent, recovery);
    try {
      agent.followup(message);
    } catch (error) {
      states.delete(agent);
      throw error;
    }
  });

  ctx.on("agent/status", ({ agent, status }) => {
    if (status === "idle") finish(agent);
  });

  ctx.on("session/event", (session, event) => {
    if (event.type !== "turn/end") return;
    const agent = ctx.agents.get(session.id);
    if (agent === undefined) return;
    const state = states.get(agent);
    if (state?.phase === "active" && state.turn === event.data.turn) finish(agent);
  });

  ctx.effect(() => async () => {
    const active = [...states.entries()];
    for (const [agent, state] of active) {
      if (state.phase === "active") {
        agent.cancel({ kind: "hook", reason: "final-response-recovery:disposed" }, { keepInbox: true });
      }
    }
    await Promise.allSettled(active.map(async ([agent, state]) => {
      if (state.phase === "active") await agent.whenIdle();
      finish(agent);
    }));
  });
}
