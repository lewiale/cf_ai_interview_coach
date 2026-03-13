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

type AIMessage = { role: "system" | "user"; content: string };

/**
 * Run an AI call with a single retry on transient failure.
 * Accepts a messages array so callers can separate system instructions
 * from user-supplied data — the primary prompt injection defense.
 */
async function runAIWithRetry(
  ai: Ai,
  messages: AIMessage[],
  retries = AI_RETRY_ATTEMPTS,
): Promise<string> {
  let lastError: unknown;
  for (let attempt = 0; attempt <= retries; attempt++) {
    try {
      const result = (await ai.run(MODEL, { messages })) as { response: string };
      return result.response;
    } catch (err) {
      lastError = err;
      if (attempt < retries) {
        console.warn(`[AI] attempt ${attempt + 1} failed, retrying...`, err);
      }
    }
  }
  throw lastError;
}

/** Strip markdown fences that the LLM sometimes wraps around JSON. */
function stripFences(text: string): string {
  return text.replace(/```(?:json)?\s*|```/g, "").trim();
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
  initialState: InterviewState = {
    role: "",
    phase: "idle",
    questionIndex: 0,
    totalQuestions: TOTAL_QUESTIONS,
    questions: [],
    pairs: [],
    answers: [],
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

    // ── FIX #3: Prompt injection defense ───────────────────────────────────
    // System role carries instructions; user role carries the data.
    // LLMs are trained to privilege system messages over user messages.
    const systemPrompt = `You are a senior technical interviewer at Cloudflare.
Your task is to generate exactly ${TOTAL_QUESTIONS} interview questions.
Mix behavioral and technical questions. Cloudflare's stack includes Go, TypeScript/JavaScript, Rust, C/C++, Python.
Return ONLY a JSON array of strings, no extra text. Example: ["Q1?","Q2?","Q3?","Q4?","Q5?"]`;

    const userContent = `Generate questions for the following role:
<role>${role}</role>`;

    let questions: string[] = [];
    try {
      const raw = await runAIWithRetry(this.env.AI, [
        { role: "system", content: systemPrompt },
        { role: "user", content: userContent },
      ]);
      const cleaned = stripFences(raw);
      questions = JSON.parse(cleaned);
      if (!Array.isArray(questions) || questions.length < TOTAL_QUESTIONS) {
        throw new Error(`Expected ${TOTAL_QUESTIONS} questions, got ${questions.length}`);
      }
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

    // ── FIX #1: No stale state — write a complete fresh state object ──────
    this.setState({
      role,
      phase: "questioning",
      questionIndex: 0,
      totalQuestions: TOTAL_QUESTIONS,
      questions,
      pairs: [],
      answers: [],
      currentQuestion: questions[0],
    });

    // ── FIX #5: Escape LLM-generated question text before sending ─────────
    this.send(connection, {
      type: "question",
      text: `**Question 1 of ${TOTAL_QUESTIONS}:** ${escapeHtml(questions[0])}`,
      questionIndex: 1,
      total: TOTAL_QUESTIONS,
    });
  }

  // ─── Handle a user's answer ──────────────────────────────────────────────
  //
  // V3 CHANGE: No AI call here. We store the answer locally and immediately
  // send the next question. This drops per-answer LLM calls from 5 to 0.
  // All scoring happens in batchEvaluate() after the final answer.

  private async handleAnswer(connection: any, rawAnswer: string) {
    // ── FIX #1: Read state fresh each time, never stash in a variable ─────
    if (this.state.phase !== "questioning") {
      this.send(connection, {
        type: "error",
        text: "No active question right now. Wait for the next question or start a new interview.",
      });
      return;
    }

    const answer = rawAnswer.trim().slice(0, MAX_ANSWER_LENGTH);
    if (answer.length === 0) {
      this.send(connection, { type: "error", text: "Answer cannot be empty." });
      return;
    }

    // Store this answer — read current state fresh, write immediately
    const newAnswers = [...this.state.answers, answer];
    const nextIndex = this.state.questionIndex + 1;

    if (nextIndex < this.state.totalQuestions) {
      // ── More questions to go — advance and send next question ──────────
      const nextQ = this.state.questions[nextIndex];

      // ── FIX #1: Build new state from this.state (live), not a snapshot ──
      this.setState({
        ...this.state,
        questionIndex: nextIndex,
        answers: newAnswers,
        currentQuestion: nextQ,
        // phase stays "questioning" — no "evaluating" needed per-answer
      });

      // ── FIX #4: No setTimeout — send next question immediately ──────────
      // The 600ms "breathing room" was a UX concern, not a backend concern.
      // The client can pace rendering if needed.
      this.send(connection, {
        type: "question",
        text: `**Question ${nextIndex + 1} of ${this.state.totalQuestions}:** ${escapeHtml(nextQ)}`,
        questionIndex: nextIndex + 1,
        total: this.state.totalQuestions,
      });
    } else {
      // ── Last answer collected — transition to batch evaluation ──────────
      // ── FIX #1: Read this.state fresh for the write ─────────────────────
      this.setState({
        ...this.state,
        phase: "evaluating",
        answers: newAnswers,
        currentQuestion: "",
      });

      console.log(`[Interview] All ${this.state.totalQuestions} answers collected, starting batch evaluation`);
      await this.batchEvaluateAndSummarize(connection);
    }
  }

  // ─── Batch evaluate + summarize (replaces 5 per-answer AI calls + 1 summary = 6 → 2 calls) ──

  private async batchEvaluateAndSummarize(connection: any) {
    this.send(connection, {
      type: "status",
      text: "📝 Evaluating all your answers...",
    });

    const { questions, answers, role } = this.state;

    // ── Build the Q&A block for the batch evaluation prompt ───────────────
    const qaPairs = questions.map((q, i) =>
      `<pair index="${i + 1}">
<question>${q}</question>
<candidate_answer>${answers[i]}</candidate_answer>
</pair>`
    ).join("\n");

    // ── AI CALL 2 of 3: Batch evaluation ─────────────────────────────────
    // ── FIX #3: System/user role separation + XML delimiters ──────────────
    const evalSystem = `You are a strict but fair technical interviewer at Cloudflare evaluating a candidate for the "${role}" role.
You will receive ${TOTAL_QUESTIONS} question-answer pairs wrapped in XML tags.
Score each answer from 1 to 10 and give 1-2 sentences of specific, constructive feedback.
Return ONLY a JSON array in this exact format, no extra text:
[{"score": 7, "feedback": "Your feedback here."}, {"score": 5, "feedback": "..."}, ...]
The array must have exactly ${TOTAL_QUESTIONS} objects, one per question in order.`;

    const evalUser = `Evaluate these interview responses:
${qaPairs}`;

    let scoredPairs: QAPair[] = [];

    try {
      const raw = await runAIWithRetry(this.env.AI, [
        { role: "system", content: evalSystem },
        { role: "user", content: evalUser },
      ]);
      const cleaned = stripFences(raw);
      const parsed = JSON.parse(cleaned);

      if (!Array.isArray(parsed) || parsed.length < TOTAL_QUESTIONS) {
        throw new Error(`Expected ${TOTAL_QUESTIONS} evaluations, got ${parsed.length}`);
      }

      scoredPairs = questions.map((q, i) => {
        const entry = parsed[i];
        const rawScore = Number(entry?.score);
        const score = Number.isFinite(rawScore)
          ? Math.min(10, Math.max(1, Math.round(rawScore)))
          : 5;
        const feedback =
          typeof entry?.feedback === "string" && entry.feedback.length > 0
            ? entry.feedback
            : "Good effort — keep practicing!";
        return { question: q, answer: answers[i], score, feedback };
      });
    } catch (err) {
      console.error("[Interview] Batch evaluation failed, using default scores:", err);
      scoredPairs = questions.map((q, i) => ({
        question: q,
        answer: answers[i],
        score: 5,
        feedback: "Good effort — keep practicing!",
      }));
    }

    const scores = scoredPairs.map((p) => p.score);
    console.log(`[Interview] Batch scores: [${scores.join(", ")}]`);

    // ── AI CALL 3 of 3: Personalized summary ─────────────────────────────
    this.send(connection, {
      type: "status",
      text: "📊 Generating your interview summary...",
    });

    const totalScore = scoredPairs.reduce((sum, p) => sum + p.score, 0);
    const avg = (totalScore / scoredPairs.length).toFixed(1);

    // ── FIX #5: Escape all LLM-generated text in the recap ───────────────
    const recapLines = scoredPairs
      .map((p, i) => `Q${i + 1}: Score ${p.score}/10. ${p.feedback}`)
      .join("\n");

    // ── FIX #3: System/user role separation for summary prompt ────────────
    const summarySystem = `You are a senior engineering mentor at Cloudflare.
A candidate just completed a mock interview for the "${role}" role.
Write a 3-4 sentence personalized summary: highlight their strongest area, their weakest area, and one concrete tip to improve.
Be encouraging but honest.`;

    const summaryUser = `Here are the candidate's results:
${recapLines}`;

    let summaryText = `Interview complete! Average score: ${avg}/10.`;

    try {
      const raw = await runAIWithRetry(this.env.AI, [
        { role: "system", content: summarySystem },
        { role: "user", content: summaryUser },
      ]);
      summaryText = raw.trim();
    } catch (err) {
      console.error("[Interview] Summary generation failed:", err);
    }

    // ── FIX #1: Read this.state fresh for the final state write ───────────
    this.setState({
      ...this.state,
      phase: "complete",
      pairs: scoredPairs,
    });

    console.log(`[Interview] Session complete — avg score: ${avg}/10`);

    // ── FIX #5: Escape ALL LLM-generated text before sending ──────────────
    this.send(connection, {
      type: "summary",
      averageScore: avg,
      totalQuestions: scoredPairs.length,
      text: escapeHtml(summaryText),
      pairs: scoredPairs.map((p) => ({
        question: escapeHtml(p.question),
        score: p.score,
        feedback: escapeHtml(p.feedback),
      })),
    });
  }

  // ─── Reset ─────────────────────────────────────────────────────────────────

  private async resetSession(connection: any) {
    console.log("[Interview] Session reset");
    // Spread + fresh arrays to avoid shared-reference mutation
    this.setState({ ...this.initialState, pairs: [], questions: [], answers: [] });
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
