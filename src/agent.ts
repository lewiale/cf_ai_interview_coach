import { Agent } from "agents";
import type { Env, InterviewState, QAPair } from "./types";
import {
  TOTAL_QUESTIONS,
  MAX_ANSWER_LENGTH,
  MAX_ROLE_LENGTH,
  RATE_LIMIT_WINDOW_MS,
  AI_RETRY_ATTEMPTS,
} from "./types";

const MODEL = "@cf/meta/llama-3.3-70b-instruct-fp8-fast";

// ── Helpers ──────────────────────────────────────────────────────────────────

/** Run an AI call with a single retry on transient failure. */
async function runAIWithRetry(
  ai: Ai,
  prompt: string,
  retries = AI_RETRY_ATTEMPTS,
): Promise<string> {
  let lastError: unknown;
  for (let attempt = 0; attempt <= retries; attempt++) {
    try {
      const result = await ai.run(MODEL, {
        messages: [{ role: "user", content: prompt }],
        stream: false,
        max_tokens: 2048, // prevent truncation on longer responses
      });

      console.log("[AI] Raw response type:", typeof result, JSON.stringify(result).slice(0, 300));

      // Workers AI returns different shapes:
      // - { response: string }           ← most common
      // - { response: [...] }            ← sometimes returns parsed JSON directly
      // - { response: {...} }            ← same, but object
      // - string                         ← rare
      let text: string;
      if (typeof result === "string") {
        text = result;
      } else if (result && typeof result === "object") {
        const obj = result as Record<string, unknown>;
        const resp = obj.response ?? obj.result;

        if (typeof resp === "string") {
          // Normal case: response is a string
          text = resp;
        } else if (resp !== null && resp !== undefined) {
          // Response is already parsed (array or object) — stringify just that part
          text = JSON.stringify(resp);
        } else {
          text = JSON.stringify(result);
        }
      } else {
        throw new Error(`Unexpected AI response: ${typeof result}`);
      }

      if (!text || text.length === 0) {
        throw new Error("AI returned empty response");
      }

      return text;
    } catch (err) {
      lastError = err;
      if (attempt < retries) {
        console.warn(`[AI] attempt ${attempt + 1} failed, retrying...`, err);
      }
    }
  }
  throw lastError;
}

/** Extract JSON from LLM output that may contain markdown fences, preamble, or trailing text. */
function extractJSON(text: string): string {
  // 1. Strip markdown fences
  let cleaned = text.replace(/```(?:json)?\s*|```/g, "").trim();

  // 2. Try to find a JSON array [...] or object {...} within the text
  //    This handles cases where the LLM adds "Here are the questions:" before the JSON
  const arrayMatch = cleaned.match(/\[[\s\S]*\]/);
  if (arrayMatch) return arrayMatch[0];

  const objectMatch = cleaned.match(/\{[\s\S]*\}/);
  if (objectMatch) return objectMatch[0];

  // 3. Fallback — return cleaned text and let JSON.parse decide
  return cleaned;
}

/** Escape HTML to prevent XSS from LLM outputs rendered in innerHTML. */
function escapeHtml(text: string): string {
  return text
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;");
}

// ── Agent ────────────────────────────────────────────────────────────────────

export class InterviewAgent extends Agent<Env, InterviewState> {
  /** Fresh state — spread on every reset to avoid shared-reference mutations. */
  initialState: InterviewState = {
    role: "",
    phase: "idle",
    questionIndex: 0,
    totalQuestions: TOTAL_QUESTIONS,
    questions: [],
    pairs: [],
    currentQuestion: "",
  };

  /** Per-connection timestamp of last accepted message (rate limiting). */
  private lastMessageAt = new Map<string, number>();

  // ─── WebSocket lifecycle ─────────────────────────────────────────────────

  async onMessage(connection: any, rawMessage: string) {
    // ── Rate limiting ──────────────────────────────────────────────────────
    const connId: string = (connection as any).id ?? "default";
    const now = Date.now();
    const last = this.lastMessageAt.get(connId) ?? 0;
    if (now - last < RATE_LIMIT_WINDOW_MS) {
      this.send(connection, {
        type: "error",
        text: "You're sending messages too quickly. Please wait a moment.",
      });
      return;
    }
    this.lastMessageAt.set(connId, now);

    // ── Parse ──────────────────────────────────────────────────────────────
    let msg: { type: string; payload?: string };
    try {
      msg = JSON.parse(rawMessage);
    } catch {
      this.send(connection, { type: "error", text: "Invalid message format." });
      return;
    }

    // ── Route ──────────────────────────────────────────────────────────────
    switch (msg.type) {
      case "start":
        await this.startInterview(connection, msg.payload ?? "Software Engineer");
        break;
      case "answer":
        await this.handleAnswer(connection, msg.payload ?? "");
        break;
      case "reset":
        await this.resetSession(connection);
        break;
      default:
        this.send(connection, {
          type: "error",
          text: `Unknown message type: ${msg.type}`,
        });
    }
  }

  // ─── Start a new interview ───────────────────────────────────────────────

  private async startInterview(connection: any, rawRole: string) {
    // Validate role length
    const role = rawRole.trim().slice(0, MAX_ROLE_LENGTH);
    if (role.length === 0) {
      this.send(connection, { type: "error", text: "Role cannot be empty." });
      return;
    }

    // Prevent re-starting mid-interview
    if (this.state.phase === "questioning" || this.state.phase === "evaluating") {
      this.send(connection, {
        type: "error",
        text: "An interview is already in progress. Reset first.",
      });
      return;
    }

    console.log(`[Interview] Starting session for role="${role}"`);

    this.send(connection, {
      type: "status",
      text: `🎙️ Starting your **${escapeHtml(role)}** interview. Generating questions...`,
    });

    const prompt = `You are a senior technical interviewer at Cloudflare hiring for a "${role}" position.
Generate exactly ${TOTAL_QUESTIONS} interview questions. Mix behavioral and technical questions relevant to the role.
Cloudflare's stack includes Go, TypeScript/JavaScript, Rust, C/C++, Python. Weight towards these.
Return ONLY a JSON array of strings, no extra text. Example: ["Q1?","Q2?","Q3?","Q4?","Q5?"]`;

    let questions: string[] = [];
    try {
      const raw = await runAIWithRetry(this.env.AI, prompt);
      console.log("[Interview] Raw question response:", raw.slice(0, 300));
      const cleaned = extractJSON(raw);
      console.log("[Interview] Extracted JSON:", cleaned.slice(0, 300));
      questions = JSON.parse(cleaned);
      if (!Array.isArray(questions) || questions.length < TOTAL_QUESTIONS) {
        throw new Error(`Expected ${TOTAL_QUESTIONS} questions, got ${questions.length}`);
      }
      // Trim to exact count in case the model returns extras
      questions = questions.slice(0, TOTAL_QUESTIONS);
    } catch (err) {
      console.error("[Interview] Question generation failed, using fallbacks:", err);
      questions = [
        `Tell me about a challenging technical project you worked on as a ${role}.`,
        "How do you approach debugging a production issue under time pressure?",
        "Explain how DNS resolution works end-to-end.",
        "What's the difference between TCP and UDP, and when would you use each?",
        "Describe a time you had to collaborate across teams to ship a feature.",
      ];
    }

    this.setState({
      role,
      phase: "questioning",
      questionIndex: 0,
      totalQuestions: TOTAL_QUESTIONS,
      questions,
      pairs: [],
      currentQuestion: questions[0],
    });

    this.send(connection, {
      type: "question",
      text: `**Question 1 of ${TOTAL_QUESTIONS}:** ${questions[0]}`,
      questionIndex: 1,
      total: TOTAL_QUESTIONS,
    });
  }

  // ─── Handle a user's answer ──────────────────────────────────────────────

  private async handleAnswer(connection: any, rawAnswer: string) {
    const s = this.state;

    // Guard: must be in "questioning" phase — blocks concurrent answers
    if (s.phase !== "questioning") {
      this.send(connection, {
        type: "error",
        text: "No active question right now. Wait for the next question or start a new interview.",
      });
      return;
    }

    // Validate answer length
    const answer = rawAnswer.trim().slice(0, MAX_ANSWER_LENGTH);
    if (answer.length === 0) {
      this.send(connection, { type: "error", text: "Answer cannot be empty." });
      return;
    }

    // Transition to "evaluating" immediately to block concurrent submissions
    this.setState({ ...s, phase: "evaluating" });

    this.send(connection, { type: "status", text: "⏳ Evaluating your answer..." });

    const currentQ = s.questions[s.questionIndex];

    const evalPrompt = `You are a strict but fair technical interviewer at Cloudflare for the role "${s.role}".
Question asked: "${currentQ}"
Candidate's answer: "${answer}"

Score the answer from 1 to 10 and give 1-2 sentences of specific, constructive feedback.
Return ONLY valid JSON in this exact format: {"score": 7, "feedback": "Your feedback here."}`;

    let score = 5;
    let feedback = "Good effort — keep practicing!";

    try {
      const raw = await runAIWithRetry(this.env.AI, evalPrompt);
      console.log(`[Interview] Raw eval response Q${s.questionIndex + 1}:`, raw.slice(0, 300));
      const cleaned = extractJSON(raw);
      const parsed = JSON.parse(cleaned);
      const rawScore = Number(parsed.score);
      score = Number.isFinite(rawScore)
        ? Math.min(10, Math.max(1, Math.round(rawScore)))
        : 5;
      if (typeof parsed.feedback === "string" && parsed.feedback.length > 0) {
        feedback = parsed.feedback;
      }
    } catch (err) {
      console.error(`[Interview] Evaluation failed for Q${s.questionIndex + 1}:`, err);
      // Keep defaults — user still gets a score
    }

    console.log(`[Interview] Q${s.questionIndex + 1} scored ${score}/10`);

    const pair: QAPair = { question: currentQ, answer, score, feedback };
    const newPairs = [...s.pairs, pair];
    const nextIndex = s.questionIndex + 1;

    this.send(connection, {
      type: "feedback",
      score,
      text: `**Score: ${score}/10** — ${feedback}`,
    });

    if (nextIndex < s.totalQuestions) {
      const nextQ = s.questions[nextIndex];
      this.setState({
        ...s,
        phase: "questioning", // back to questioning for next Q
        questionIndex: nextIndex,
        pairs: newPairs,
        currentQuestion: nextQ,
      });

      // Small delay so the user can read feedback before the next question
      setTimeout(() => {
        this.send(connection, {
          type: "question",
          text: `**Question ${nextIndex + 1} of ${s.totalQuestions}:** ${nextQ}`,
          questionIndex: nextIndex + 1,
          total: s.totalQuestions,
        });
      }, 600);
    } else {
      this.setState({
        ...s,
        phase: "complete",
        pairs: newPairs,
        currentQuestion: "",
      });
      await this.sendSummary(connection, newPairs, s.role);
    }
  }

  // ─── Final summary ─────────────────────────────────────────────────────────

  private async sendSummary(connection: any, pairs: QAPair[], role: string) {
    this.send(connection, {
      type: "status",
      text: "📊 Generating your full interview summary...",
    });

    const totalScore = pairs.reduce((sum, p) => sum + p.score, 0);
    const avg = (totalScore / pairs.length).toFixed(1);

    const recapLines = pairs
      .map((p, i) => `Q${i + 1}: "${p.question}" → Score ${p.score}/10. ${p.feedback}`)
      .join("\n");

    const summaryPrompt = `You are a senior engineering mentor at Cloudflare.
A candidate just completed a mock interview for the role "${role}".
Here are their results:
${recapLines}

Write a 3-4 sentence personalized summary: highlight their strongest area, their weakest area, and one concrete tip to improve.
Be encouraging but honest.`;

    let summaryText = `Interview complete! Average score: ${avg}/10.`;

    try {
      const raw = await runAIWithRetry(this.env.AI, summaryPrompt);
      summaryText = raw.trim();
    } catch (err) {
      console.error("[Interview] Summary generation failed:", err);
      // Keep the default summary text
    }

    console.log(`[Interview] Session complete — avg score: ${avg}/10`);

    this.send(connection, {
      type: "summary",
      averageScore: avg,
      totalQuestions: pairs.length,
      text: summaryText,
      pairs: pairs.map((p) => ({
        question: p.question,
        score: p.score,
        feedback: p.feedback,
      })),
    });
  }

  // ─── Reset ─────────────────────────────────────────────────────────────────

  private async resetSession(connection: any) {
    console.log("[Interview] Session reset");
    // Spread to avoid mutating the shared initialState object
    this.setState({ ...this.initialState, pairs: [], questions: [] });
    this.send(connection, {
      type: "reset",
      text: "Session cleared. Enter a role to start a new interview.",
    });
  }

  // ─── Helper ────────────────────────────────────────────────────────────────

  private send(connection: any, data: object) {
    try {
      connection.send(JSON.stringify(data));
    } catch (err) {
      console.warn("[WS] Failed to send message — connection may have closed:", err);
    }
  }
}
