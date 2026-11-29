import { mkdirSync } from "node:fs";
import path from "node:path";
import { DatabaseSync } from "node:sqlite";
import { config } from "../config.js";

const SCHEMA = `
CREATE TABLE IF NOT EXISTS apps (
  id TEXT PRIMARY KEY,
  name TEXT NOT NULL UNIQUE,
  token TEXT NOT NULL,
  handles_json TEXT NOT NULL,
  description TEXT,
  last_seen INTEGER NOT NULL,
  offline_at INTEGER,
  created_at INTEGER NOT NULL
);
CREATE TABLE IF NOT EXISTS messages (
  id TEXT PRIMARY KEY,
  from_app TEXT NOT NULL,
  to_app TEXT NOT NULL,
  body TEXT NOT NULL,
  reply_to TEXT,
  kind TEXT,
  payload_json TEXT,
  sent_at INTEGER NOT NULL,
  acked_at INTEGER,
  expired_at INTEGER,
  attempt INTEGER NOT NULL DEFAULT 0,
  lease_expires_at INTEGER,
  available_at INTEGER,
  dead_letter_reason TEXT,
  last_nack_detail TEXT
);
CREATE INDEX IF NOT EXISTS idx_messages_inbox ON messages(to_app, acked_at, expired_at, lease_expires_at);
CREATE TABLE IF NOT EXISTS blobs (
  sha256 TEXT PRIMARY KEY, size INTEGER NOT NULL, mime TEXT NOT NULL,
  created_at INTEGER NOT NULL, last_referenced_at INTEGER
);
CREATE TABLE IF NOT EXISTS blob_uploaders (
  sha256 TEXT NOT NULL REFERENCES blobs(sha256) ON DELETE CASCADE,
  uploader TEXT NOT NULL, PRIMARY KEY(sha256, uploader)
);
CREATE TABLE IF NOT EXISTS message_attachments (
  message_id TEXT NOT NULL REFERENCES messages(id) ON DELETE CASCADE, position INTEGER NOT NULL,
  sha256 TEXT NOT NULL REFERENCES blobs(sha256), mime TEXT NOT NULL, name TEXT, meta_json TEXT,
  PRIMARY KEY(message_id, position)
);
CREATE INDEX IF NOT EXISTS idx_attachments_blob ON message_attachments(sha256);
`;

let db: DatabaseSync | undefined;

export function getDb(): DatabaseSync {
  if (db) return db;
  mkdirSync(path.dirname(config.mailbox.dbPath), { recursive: true });
  const database = new DatabaseSync(config.mailbox.dbPath);
  try {
    database.exec("PRAGMA busy_timeout = 5000;");
    database.exec("PRAGMA journal_mode = WAL;");
    database.exec("PRAGMA foreign_keys = ON;");
    database.exec(SCHEMA);
    db = database;
    return database;
  } catch (error) { database.close(); throw error; }
}

export function transaction<T>(run: () => T): T {
  const database = getDb(); database.exec("BEGIN IMMEDIATE");
  try { const result = run(); database.exec("COMMIT"); return result; }
  catch (error) { database.exec("ROLLBACK"); throw error; }
}

export function closeDb(): void { db?.close(); db = undefined; }
