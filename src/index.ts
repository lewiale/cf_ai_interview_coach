import { routeAgentRequest } from "agents";
import { InterviewAgent } from "./agent";
import type { Env } from "./types";

export { InterviewAgent };

export default {
  async fetch(request: Request, env: Env, ctx: ExecutionContext): Promise<Response> {
    const url = new URL(request.url);

    if (url.pathname.startsWith("/agent")) {
      // The Agents SDK reads the ?session= query param from the request URL
      // to derive the Durable Object ID. This means the same session ID from
      // the client always routes to the same DO instance (memory retention).
      // Do NOT generate or override session IDs here — let the client own it.
      const agentResponse = await routeAgentRequest(request, env, {
        agent: "INTERVIEW_AGENT",
        prefix: "/agent",
      });

      if (agentResponse) return agentResponse;
    }

    return new Response("Not found", { status: 404 });
  },
};
