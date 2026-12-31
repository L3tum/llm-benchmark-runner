import { join } from "node:path";
import { pathToFileURL } from "node:url";
import type {
  BashOperations,
  ExtensionAPI,
} from "@earendil-works/pi-coding-agent";

// The runner keeps this extension outside the little-coder checkout. Resolve
// the pinned package explicitly instead of relying on Node's ESM lookup from
// this file's directory (NODE_PATH is not consulted for ESM imports).
const littleCoderRoot = process.env.LITTLE_CODER_ROOT;
if (!littleCoderRoot) {
  throw new Error("LITTLE_CODER_ROOT must point at the pinned little-coder checkout");
}
const codingAgentEntry = join(
  littleCoderRoot,
  "node_modules",
  "@earendil-works",
  "pi-coding-agent",
  "dist",
  "index.js",
);
const { createBashTool } = (await import(pathToFileURL(codingAgentEntry).href)) as typeof import("@earendil-works/pi-coding-agent");

const SHELL_PREFIX = "__LC_TB_SHELL__:";

/**
 * Route Pi's bash tool through the RPC UI request handled by PiRpc.
 * This is independent of LITTLE_CODER_TB_MODE: DeepSWE always uses Pier's
 * environment.exec() backend, never the host shell.
 */
export default function deepSweShellExtension(pi: ExtensionAPI) {
  const hostCwd = process.cwd();
  const localBash = createBashTool(hostCwd);

  pi.registerTool({
    ...localBash,
    async execute(id, params, signal, onUpdate, ctx) {
      const operations: BashOperations = {
        async exec(command, _cwd, { onData, timeout }) {
          const response = await ctx.ui.input(
            `${SHELL_PREFIX}${JSON.stringify({
              op: "run",
              command,
              timeout: timeout ?? 30,
            })}`,
          );
          const text = typeof response === "string" ? response : String(response ?? "");
          onData?.(Buffer.from(text));
          const match = text.match(
            /\[exit=(-?\d+) cwd=.* timed_out=(?:true|false) backend=pier-env\]\s*$/,
          );
          return { exitCode: match ? Number(match[1]) : 1 };
        },
      };
      const remoteBash = createBashTool(hostCwd, { operations });
      return remoteBash.execute(id, params, signal, onUpdate, ctx);
    },
  });
}
