import { createConnection } from "node:net";

export default function (pi) {
  pi.on("session_start", (event, ctx) => {
    if (event.reason !== "startup") return;
    const path = process.env.INKWELL_PI_WARM_SOCKET;
    if (!path) return;
    delete process.env.INKWELL_PI_WARM_SOCKET;
    try {
      const model = ctx.model;
      if (!model) return;
      const byName = new Map(pi.getAllTools().map((tool) => [tool.name, tool]));
      const strict = model.compat && model.compat.supportsStrictMode === true;
      const tools = pi.getActiveTools().flatMap((name) => {
        const tool = byName.get(name);
        if (!tool) return [];
        const fn = {
          name: tool.name,
          description: tool.description,
          parameters: tool.parameters,
        };
        if (strict) fn.strict = false;
        return [{ type: "function", function: fn }];
      });
      const body = {
        model: model.id,
        messages: [{ role: "system", content: ctx.getSystemPrompt() }],
        reasoning_effort: reasoningEffort(pi, model),
      };
      if (tools.length > 0) body.tools = tools;
      const socket = createConnection(path);
      socket.on("error", () => socket.destroy());
      socket.end(JSON.stringify(body));
    } catch {}
  });
}

function reasoningEffort(pi, model) {
  if (!model.reasoning || (model.compat && model.compat.supportsReasoningEffort === false)) {
    return undefined;
  }
  const level = pi.getThinkingLevel();
  const mapped = model.thinkingLevelMap && model.thinkingLevelMap[level];
  if (mapped === null) return undefined;
  if (typeof mapped === "string") return mapped;
  return level === "off" ? undefined : level;
}
