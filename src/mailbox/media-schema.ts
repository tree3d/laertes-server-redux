import { z } from "zod";
import { MailboxError } from "./types.js";

export const shaSchema = z.string().regex(/^[a-f0-9]{64}$/);
export const mimeSchema = z.string().max(127).regex(/^[a-z]+\/[a-zA-Z0-9.+-]+$/);
export const kindSchema = z.string().max(128).regex(/^[a-z0-9_]+(\.[a-z0-9_]+)+$/);

export const registrationSchema = z.object({
  name: z.string().trim().min(1).max(200),
  role: z.literal("app", { errorMap: () => ({ message: 'This mailbox accepts only role "app" registrations' }) }),
  delivery_mode: z.literal("lease").optional(),
  handles: z.array(kindSchema).max(64).refine((v) => new Set(v).size === v.length, "Duplicate handles").default([]),
  description: z.string().max(200).optional(),
});

const jsonObject = z.record(z.unknown()).refine((value) => Buffer.byteLength(JSON.stringify(value)) <= 65536, "JSON object exceeds 64 KiB");
const attachmentInputSchema = z.object({
  sha256: shaSchema.optional(), inline_base64: z.string().max(349528).optional(),
  mime: mimeSchema, name: z.string().max(255).optional(), meta: jsonObject.optional(),
}).strict().refine((v) => (v.sha256 !== undefined) !== (v.inline_base64 !== undefined), "Exactly one of sha256 or inline_base64 is required");

// Unknown envelope fields (topic, priority, dedupe_key) are stripped, not rejected.
export const sendEnvelopeSchema = z.object({
  to: z.string().trim().min(1).max(200),
  body: z.string().refine((v) => !!v.trim(), "body is required"),
  reply_to: z.string().max(200).nullish().transform((v) => v ?? undefined),
  kind: kindSchema.optional(),
  require_live: z.boolean().optional(),
  payload: jsonObject.optional(),
  attachments: z.array(attachmentInputSchema).max(32).optional(),
});

export const nackSchema = z.object({
  message_ids: z.array(z.string()).min(1),
  reason: z.enum(["wrong_recipient", "checksum_mismatch", "fetch_failed", "handler_error", "invalid_message", "unsupported_kind"]),
  retry: z.boolean(), detail: z.string().max(2000).optional(),
}).strict();

export function decodeInline(value: string): Buffer {
  if (!/^(?:[A-Za-z0-9+/]{4})*(?:[A-Za-z0-9+/]{2}==|[A-Za-z0-9+/]{3}=)?$/.test(value)) throw new MailboxError("invalid", "Invalid inline_base64");
  const bytes = Buffer.from(value, "base64");
  if (bytes.length > 262144) throw new MailboxError("invalid", "inline_base64 exceeds 256 KiB");
  if (bytes.toString("base64") !== value) throw new MailboxError("invalid", "Noncanonical inline_base64");
  return bytes;
}
