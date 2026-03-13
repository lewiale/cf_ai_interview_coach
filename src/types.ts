export interface Env {
  INTERVIEW_AGENT: DurableObjectNamespace;
  AI: Ai;
}

export type InterviewPhase =
  | "idle"         // waiting for user to set a role
  | "questioning"  // actively asking questions, accepting answers
  | "evaluating"   // all answers collected — batch AI scoring in progress
  | "complete";    // session finished, showing summary

export interface QAPair {
  question: string;
  answer: string;
  score: number;       // 1–10
  feedback: string;
}

export interface InterviewState {
  role: string;
  phase: InterviewPhase;
  questionIndex: number;
  totalQuestions: number;
  questions: string[];
  pairs: QAPair[];         // scored pairs (populated after batch eval)
  answers: string[];       // raw answers collected during questioning
  currentQuestion: string;
}

// ── Limits ───────────────────────────────────────────────────────────────────
export const TOTAL_QUESTIONS = 5;
export const MAX_ANSWER_LENGTH = 5_000;   // chars — keeps LLM context safe
export const MAX_ROLE_LENGTH = 120;        // chars
export const RATE_LIMIT_WINDOW_MS = 2_000; // min time between messages
export const AI_RETRY_ATTEMPTS = 1;        // retry once on transient failure
