import { randomBytes, randomUUID } from "node:crypto";
import { config } from "../config.js";
import { availableBlob, messageAttachments, sweepBlobs, uploadBlob } from "./blobs.js";
import { getDb, transaction } from "./db.js";
import { decodeInline, nackSchema, registrationSchema, sendEnvelopeSchema } from "./media-schema.js";
import { MailboxError, type AppDirectoryEntry, type MailboxMessage, type RecipientState } from "./types.js";

/**
 * App-only mailbox: long-running apps (ai-sketch and its peers) register with a
 * stable name, address one exact app, and receive with at-least-once leases.
 */

const MAX_LONG_POLL_MS = 25_000;
const LONG_POLL_INTERVAL_MS = 500;
const RETENTION_MS = 24 * 60 * 60 * 1000;

interface AppRow {
  id: string; name: string; token: string; handles_json: string; description: string | null;
  last_seen: number; offline_at: number | null; created_at: number;
}
interface MessageRow {
  id: string; from_app: string; to_app: string; body: string; reply_to: string | null;
  kind: string | null; payload_json: string | null; sent_at: number; acked_at: number | null;
  expired_at: number | null; attempt: number; lease_expires_at: number | null; available_at: number | null;
}

// Open long-polls per app id, counted in this process.
const openPolls = new Map<string, number>();

function appState(row: AppRow, now = Date.now()): AppDirectoryEntry {
  const connected = (openPolls.get(row.id) ?? 0) > 0;
  const live = row.offline_at === null && (connected || now - row.last_seen <= config.mailbox.appLiveSeconds * 1000);
  return { name: row.name, status: live ? "live" : "offline", connected, lastSeenAt: new Date(row.last_seen).toISOString(),
    handles: JSON.parse(row.handles_json), ...(row.description !== null ? { description: row.description } : {}) };
}

const recipientOf = (app: AppDirectoryEntry): RecipientState => ({ name: app.name, status: app.status, lastSeenAt: app.lastSeenAt });

function appByName(name: string): AppRow | undefined {
  return getDb().prepare("SELECT * FROM apps WHERE name = ?").get(name) as unknown as AppRow | undefined;
}

/** Resolves a bearer token and records the call as a heartbeat. */
export function authenticate(token: string): AppRow {
  const row = token ? getDb().prepare("SELECT * FROM apps WHERE token = ?").get(token) as unknown as AppRow | undefined : undefined;
  if (!row) throw new MailboxError("unauthorized", "Unknown or expired mailbox token");
  getDb().prepare("UPDATE apps SET last_seen = ? WHERE id = ?").run(Date.now(), row.id);
  return row;
}

/** Idempotent by name: a restarted app reclaims its inbox and gets a fresh token. */
export function registerApp(raw: unknown): { agent_id: string; token: string } {
  const parsed = registrationSchema.safeParse(raw);
  if (!parsed.success) throw new MailboxError("invalid", parsed.error.issues.map((i) => `${i.path.join(".")}: ${i.message}`).join("; "));
  const { name, handles, description } = parsed.data;
  const now = Date.now(), token = randomBytes(24).toString("hex");
  return transaction(() => {
    const existing = appByName(name);
    if (existing) {
      getDb().prepare("UPDATE apps SET token = ?, handles_json = ?, description = ?, last_seen = ?, offline_at = NULL WHERE id = ?")
        .run(token, JSON.stringify(handles), description ?? null, now, existing.id);
      return { agent_id: existing.id, token };
    }
    const id = randomUUID();
    getDb().prepare("INSERT INTO apps (id, name, token, handles_json, description, last_seen, created_at) VALUES (?, ?, ?, ?, ?, ?, ?)")
      .run(id, name, token, JSON.stringify(handles), description ?? null, now, now);
    return { agent_id: id, token };
  });
}

export function listApps(token: string, filter: { kind?: string; liveOnly?: boolean } = {}): AppDirectoryEntry[] {
  authenticate(token);
  const rows = getDb().prepare("SELECT * FROM apps ORDER BY name").all() as unknown as AppRow[];
  return rows.map((row) => appState(row))
    .filter((app) => (!filter.kind || app.handles.includes(filter.kind)) && (!filter.liveOnly || app.status === "live"));
}

export function goOffline(token: string): { offline: true } {
  const row = authenticate(token);
  getDb().prepare("UPDATE apps SET offline_at = ? WHERE id = ?").run(Date.now(), row.id);
  return { offline: true };
}

/** Checks the one exact app recipient: it exists, handles `kind`, and (unless opted out) is live. */
function checkRecipient(to: string, kind: string | undefined, requireLive: boolean): RecipientState {
  const row = appByName(to);
  if (!row) throw new MailboxError("INVALID_APP_RECIPIENT", `Unknown app "${to}": address one exact registered app name`);
  const app = appState(row);
  if (kind !== undefined && !app.handles.includes(kind))
    throw new MailboxError("KIND_NOT_HANDLED", `${app.name} does not handle ${kind}`, { handles: app.handles });
  const recipient = recipientOf(app);
  if (requireLive && app.status !== "live") throw new MailboxError("RECIPIENT_NOT_LIVE", `${app.name} is offline`, { recipient });
  return recipient;
}

export async function send(token: string, raw: unknown) {
  const sender = authenticate(token);
  const parsed = sendEnvelopeSchema.safeParse(raw);
  if (!parsed.success) {
    const toIssue = parsed.error.issues.find((i) => i.path[0] === "to");
    if (toIssue) throw new MailboxError("INVALID_APP_RECIPIENT", "App senders must address one exact app name");
    throw new MailboxError("invalid", parsed.error.issues.map((i) => `${i.path.join(".")}: ${i.message}`).join("; "));
  }
  const input = parsed.data, requireLive = input.require_live ?? true;
  checkRecipient(input.to, input.kind, requireLive);
  const missing = (input.attachments ?? []).filter((a) => a.sha256 !== undefined && !availableBlob(sender.name, a.sha256)).map((a) => a.sha256);
  if (missing.length) throw new MailboxError("invalid", `Missing or unavailable blobs: ${[...new Set(missing)].join(", ")}`);
  const attachments: { sha256: string; mime: string; name?: string; meta?: Record<string, unknown> }[] = [];
  for (const a of input.attachments ?? []) {
    const sha256 = a.sha256 ?? (await uploadBlob(sender.name, (async function* () { yield decodeInline(a.inline_base64!); })(), a.mime)).sha256;
    attachments.push({ sha256, mime: a.mime, ...(a.name !== undefined ? { name: a.name } : {}), ...(a.meta !== undefined ? { meta: a.meta } : {}) });
  }
  return transaction(() => {
    // Re-check inside the write lock: the recipient may have gone offline meanwhile.
    const recipient = checkRecipient(input.to, input.kind, requireLive);
    const id = randomUUID(), now = Date.now(), db = getDb();
    db.prepare("INSERT INTO messages (id, from_app, to_app, body, reply_to, kind, payload_json, sent_at) VALUES (?, ?, ?, ?, ?, ?, ?, ?)")
      .run(id, sender.name, recipient.name, input.body, input.reply_to ?? null, input.kind ?? null, input.payload !== undefined ? JSON.stringify(input.payload) : null, now);
    for (const [position, a] of attachments.entries()) {
      if (!availableBlob(sender.name, a.sha256)) throw new MailboxError("invalid", `Missing or unavailable blob: ${a.sha256}`);
      db.prepare("INSERT INTO message_attachments (message_id, position, sha256, mime, name, meta_json) VALUES (?, ?, ?, ?, ?, ?)")
        .run(id, position, a.sha256, a.mime, a.name ?? null, a.meta !== undefined ? JSON.stringify(a.meta) : null);
      db.prepare("UPDATE blobs SET last_referenced_at = ? WHERE sha256 = ?").run(now, a.sha256);
    }
    return { message_id: id, delivered_to: 1, warnings: [] as string[], recipient };
  });
}

function toMessage(row: MessageRow, baseUrl: string): MailboxMessage {
  const attachments = messageAttachments(row.id, baseUrl);
  return {
    id: row.id, from: row.from_app, recipient: row.to_app, body: row.body, sentAt: new Date(row.sent_at).toISOString(),
    ...(row.reply_to !== null ? { replyTo: row.reply_to } : {}),
    ...(row.kind !== null ? { kind: row.kind } : {}),
    ...(row.payload_json !== null ? { payload: JSON.parse(row.payload_json) } : {}),
    ...(attachments.length ? { attachments } : {}),
    attempt: row.attempt, leaseExpiresAt: new Date(row.lease_expires_at!).toISOString(),
  };
}

const UNACKED = "to_app = ? AND acked_at IS NULL AND expired_at IS NULL";

/** Leases up to `max` messages (0 = heartbeat only), long-polling up to `waitMs`. */
export async function poll(input: { token: string; max?: number; waitMs?: number; baseUrl: string; signal?: AbortSignal }) {
  const app = authenticate(input.token);
  const max = input.max ?? 10, waitMs = Math.min(input.waitMs ?? 0, MAX_LONG_POLL_MS);
  if (!Number.isInteger(max) || max < 0 || !Number.isFinite(waitMs) || waitMs < 0) throw new MailboxError("invalid", "Invalid poll limits");
  const deadline = Date.now() + waitMs;
  if (waitMs > 0) openPolls.set(app.id, (openPolls.get(app.id) ?? 0) + 1);

  const claim = (): MessageRow[] => {
    // A replaced registration's old long-poll must not claim new mail.
    authenticate(input.token);
    if (max === 0 || input.signal?.aborted) return [];
    const db = getDb();
    return transaction(() => {
      const now = Date.now();
      db.prepare(`UPDATE messages SET expired_at = ?, dead_letter_reason = 'max_attempts', lease_expires_at = NULL
        WHERE ${UNACKED} AND attempt >= ? AND (lease_expires_at IS NULL OR lease_expires_at < ?)`)
        .run(now, app.name, config.mailbox.maxAttempts, now);
      const rows = db.prepare(`SELECT * FROM messages WHERE ${UNACKED}
        AND (lease_expires_at IS NULL OR lease_expires_at < ?) AND (available_at IS NULL OR available_at <= ?)
        ORDER BY sent_at ASC LIMIT ?`).all(app.name, now, now, max) as unknown as MessageRow[];
      const leaseUntil = now + config.mailbox.leaseSeconds * 1000;
      for (const row of rows) {
        db.prepare("UPDATE messages SET lease_expires_at = ?, available_at = NULL, attempt = attempt + 1 WHERE id = ?").run(leaseUntil, row.id);
        row.attempt += 1; row.lease_expires_at = leaseUntil;
      }
      return rows;
    });
  };

  try {
    let rows = claim();
    while (rows.length === 0 && Date.now() < deadline && !input.signal?.aborted) {
      await delay(Math.min(LONG_POLL_INTERVAL_MS, deadline - Date.now()), input.signal);
      rows = claim();
    }
    const { n } = getDb().prepare(`SELECT COUNT(*) AS n FROM messages WHERE ${UNACKED}`).get(app.name) as { n: number };
    return { messages: rows.map((row) => toMessage(row, input.baseUrl)), remaining: Math.max(0, n - rows.length) };
  } finally {
    if (waitMs > 0) {
      const count = (openPolls.get(app.id) ?? 1) - 1;
      if (count > 0) openPolls.set(app.id, count); else openPolls.delete(app.id);
    }
    getDb().prepare("UPDATE apps SET last_seen = ? WHERE id = ? AND token = ?").run(Date.now(), app.id, input.token);
  }
}

function delay(ms: number, signal?: AbortSignal): Promise<void> {
  if (signal?.aborted) return Promise.resolve();
  return new Promise((resolve) => {
    const finish = () => { clearTimeout(timer); signal?.removeEventListener("abort", finish); resolve(); };
    const timer = setTimeout(finish, ms); signal?.addEventListener("abort", finish, { once: true });
  });
}

export function ack(token: string, messageIds: unknown): { acked: number } {
  const app = authenticate(token);
  if (!Array.isArray(messageIds)) throw new MailboxError("invalid", "message_ids is required and must be an array");
  const stmt = getDb().prepare("UPDATE messages SET acked_at = ?, lease_expires_at = NULL WHERE id = ? AND to_app = ? AND acked_at IS NULL");
  const now = Date.now();
  let acked = 0;
  for (const id of messageIds) if (typeof id === "string") acked += Number(stmt.run(now, id, app.name).changes);
  return { acked };
}

/** Retry: release the lease after an exponential backoff. No retry: dead-letter now. */
export function nack(token: string, raw: unknown): { nacked: number } {
  const app = authenticate(token);
  const parsed = nackSchema.safeParse(raw);
  if (!parsed.success) throw new MailboxError("invalid", parsed.error.message);
  const input = parsed.data, now = Date.now();
  return transaction(() => {
    const rows = [...new Set(input.message_ids)].map((id) =>
      getDb().prepare("SELECT * FROM messages WHERE id = ? AND to_app = ?").get(id, app.name) as unknown as MessageRow | undefined);
    if (rows.some((r) => !r || r.acked_at !== null || r.expired_at !== null || r.lease_expires_at === null || r.lease_expires_at <= now))
      throw new MailboxError("conflict", "Messages must currently be leased to the caller");
    for (const row of rows as MessageRow[]) {
      if (input.retry) {
        getDb().prepare("UPDATE messages SET lease_expires_at = NULL, available_at = ?, last_nack_detail = ? WHERE id = ?")
          .run(now + Math.min(2 ** row.attempt * 5000, 300_000), input.detail ?? input.reason, row.id);
      } else {
        getDb().prepare("UPDATE messages SET expired_at = ?, dead_letter_reason = ?, last_nack_detail = ?, lease_expires_at = NULL WHERE id = ?")
          .run(now, input.reason, input.detail ?? null, row.id);
      }
    }
    return { nacked: rows.length };
  });
}

/** Expires mail undelivered for 24h, deletes acked/expired mail after another 24h, then unreferenced blobs. */
export function sweepMailbox(): void {
  const now = Date.now(), cutoff = now - RETENTION_MS;
  transaction(() => {
    getDb().prepare("UPDATE messages SET expired_at = ? WHERE acked_at IS NULL AND expired_at IS NULL AND sent_at < ?").run(now, cutoff);
    getDb().prepare("DELETE FROM messages WHERE (acked_at IS NOT NULL AND acked_at < ?) OR (expired_at IS NOT NULL AND expired_at < ?)").run(cutoff, cutoff);
  });
  sweepBlobs();
}
