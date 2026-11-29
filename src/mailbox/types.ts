export interface RecipientState { name: string; status: "live" | "offline"; lastSeenAt: string }
export interface AppDirectoryEntry extends RecipientState { connected: boolean; handles: string[]; description?: string }

export interface MailboxAttachment {
  sha256: string; mime: string; size: number; name?: string;
  meta?: Record<string, unknown>; url: string; localPath: string;
}

export interface MailboxMessage {
  id: string;
  from: string;
  recipient: string;
  body: string;
  sentAt: string; // ISO 8601
  replyTo?: string;
  kind?: string;
  payload?: Record<string, unknown>;
  attachments?: MailboxAttachment[];
  attempt: number;
  leaseExpiresAt: string;
}

export type MailboxErrorCode = "unauthorized" | "not_found" | "invalid" | "conflict" | "too_large"
  | "INVALID_APP_RECIPIENT" | "RECIPIENT_NOT_LIVE" | "KIND_NOT_HANDLED";

export class MailboxError extends Error {
  constructor(
    public readonly code: MailboxErrorCode,
    message: string,
    public readonly details?: { recipient?: RecipientState; handles?: string[] },
  ) {
    super(message);
    this.name = "MailboxError";
  }
}
