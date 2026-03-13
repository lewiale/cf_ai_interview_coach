import { routeAgentRequest } from "agents";
import { InterviewAgent } from "./agent";
import type { Env } from "./types";

export { InterviewAgent };

export default {
  async fetch(request: Request, env: Env, ctx: ExecutionContext): Promise<Response> {
    return (
      (await routeAgentRequest(request, env)) ??
      new Response("Not found", { status: 404 })
    );
  },
};
