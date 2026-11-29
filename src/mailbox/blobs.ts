import { createHash, randomUUID } from "node:crypto";
import { existsSync, mkdirSync, readdirSync, renameSync, statSync, unlinkSync } from "node:fs";
import { open, rm } from "node:fs/promises";
import path from "node:path";
import { config } from "../config.js";
import { logger } from "../logger.js";
import { getDb, transaction } from "./db.js";
import { mimeSchema, shaSchema } from "./media-schema.js";
import { MailboxError, type MailboxAttachment } from "./types.js";

interface BlobRow { sha256: string; size: number; mime: string; created_at: number; last_referenced_at: number | null }

const blobRoot = () => config.mailbox.blobDir;
function blobPath(sha256: string): string {
  if (!shaSchema.safeParse(sha256).success) throw new MailboxError("not_found", "Blob not found");
  return path.join(blobRoot(), sha256.slice(0, 2), sha256);
}

/** Readable by an uploader, or by the recipient of a live message that references it. */
export function availableBlob(app: string, sha: string): BlobRow | undefined {
  if (!shaSchema.safeParse(sha).success) return undefined;
  const row = getDb().prepare(`SELECT * FROM blobs b WHERE sha256 = ? AND (
      EXISTS (SELECT 1 FROM blob_uploaders u WHERE u.sha256 = b.sha256 AND u.uploader = ?)
      OR EXISTS (SELECT 1 FROM message_attachments a JOIN messages m ON m.id = a.message_id
        WHERE a.sha256 = b.sha256 AND m.to_app = ? AND m.expired_at IS NULL))`).get(sha, app, app) as unknown as BlobRow | undefined;
  return row && existsSync(blobPath(sha)) ? row : undefined;
}

export function downloadBlob(app: string, sha: string): BlobRow & { localPath: string } {
  const row = availableBlob(app, sha);
  if (!row) throw new MailboxError("not_found", "Blob not found");
  return { ...row, localPath: blobPath(sha) };
}

/** Streams to a temp file, then renames into the content-addressed store. */
export async function uploadBlob(app: string, source: AsyncIterable<Uint8Array>, mime: string, expectedSha?: string) {
  if (!mimeSchema.safeParse(mime).success) throw new MailboxError("invalid", "Invalid Content-Type");
  if (expectedSha !== undefined && !shaSchema.safeParse(expectedSha).success) throw new MailboxError("invalid", "Invalid X-Content-Sha256");
  const tmpDir = path.join(blobRoot(), "tmp"); mkdirSync(tmpDir, { recursive: true });
  const tmp = path.join(tmpDir, `${randomUUID()}.tmp`);
  const file = await open(tmp, "wx", 0o600);
  let size = 0; const hash = createHash("sha256");
  try {
    for await (const chunk of source) {
      size += chunk.byteLength;
      if (size > config.mailbox.blobMaxBytes) throw new MailboxError("too_large", "Blob exceeds MAILBOX_BLOB_MAX_BYTES");
      hash.update(chunk); await file.writeFile(chunk);
    }
    const sha256 = hash.digest("hex");
    if (expectedSha && sha256 !== expectedSha) throw new MailboxError("invalid", "X-Content-Sha256 mismatch");
    await file.close();
    return transaction(() => {
      const target = blobPath(sha256); mkdirSync(path.dirname(target), { recursive: true });
      const existed = existsSync(target);
      if (existed) unlinkSync(tmp); else renameSync(tmp, target);
      getDb().prepare("INSERT OR IGNORE INTO blobs (sha256,size,mime,created_at) VALUES (?,?,?,?)").run(sha256, size, mime, Date.now());
      getDb().prepare("INSERT OR IGNORE INTO blob_uploaders (sha256,uploader) VALUES (?,?)").run(sha256, app);
      return { sha256, size, mime, existed };
    });
  } finally { await file.close().catch(() => {}); await rm(tmp, { force: true }); }
}

export function messageAttachments(messageId: string, baseUrl: string): MailboxAttachment[] {
  const rows = getDb().prepare(`SELECT a.*, b.size FROM message_attachments a JOIN blobs b ON b.sha256 = a.sha256
    WHERE a.message_id = ? ORDER BY a.position`).all(messageId) as unknown as { sha256: string; mime: string; size: number; name: string | null; meta_json: string | null }[];
  return rows.map((r) => ({ sha256: r.sha256, mime: r.mime, size: r.size,
    ...(r.name !== null ? { name: r.name } : {}), ...(r.meta_json !== null ? { meta: JSON.parse(r.meta_json) } : {}),
    url: `${baseUrl.replace(/\/$/, "")}/mailbox/blobs/${r.sha256}`, localPath: blobPath(r.sha256) }));
}

/** Deletes blobs no message references (never-attached uploads after the orphan window) and stale temp files. */
export function sweepBlobs(): void {
  const now = Date.now(), orphanCutoff = now - config.mailbox.blobOrphanSeconds * 1000;
  let removed = 0;
  transaction(() => {
    const rows = getDb().prepare(`SELECT sha256 FROM blobs b WHERE NOT EXISTS
      (SELECT 1 FROM message_attachments a WHERE a.sha256 = b.sha256)
      AND (last_referenced_at IS NOT NULL OR created_at < ?)`).all(orphanCutoff) as unknown as { sha256: string }[];
    for (const { sha256 } of rows) {
      try { if (existsSync(blobPath(sha256))) unlinkSync(blobPath(sha256)); }
      catch (error) { logger.warn("Mailbox blob sweep could not remove file", { sha256, error: String(error) }); continue; }
      getDb().prepare("DELETE FROM blobs WHERE sha256 = ?").run(sha256); removed++;
    }
  });
  const tmpDir = path.join(blobRoot(), "tmp");
  if (existsSync(tmpDir)) for (const entry of readdirSync(tmpDir, { withFileTypes: true })) {
    const filename = path.join(tmpDir, entry.name);
    try { if (entry.isFile() && statSync(filename).mtimeMs < now - 3600_000) unlinkSync(filename); }
    catch (error) { logger.warn("Mailbox tmp sweep could not remove file", { file: entry.name, error: String(error) }); }
  }
  if (removed) logger.info("Mailbox blob sweep removed blobs", { removed });
}
