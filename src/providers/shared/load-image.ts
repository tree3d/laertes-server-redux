import { readFile } from "node:fs/promises";
import path from "node:path";

export interface LoadedImage {
  buffer: Buffer;
  mimeType: string;
  filename: string;
}

const MIME_BY_EXT: Record<string, string> = {
  ".png": "image/png",
  ".jpg": "image/jpeg",
  ".jpeg": "image/jpeg",
  ".webp": "image/webp",
};

const DATA_URI_RE = /^data:([^;]+);base64,(.+)$/s;

function extFromMime(mimeType: string): string {
  if (mimeType === "image/jpeg") return "jpg";
  if (mimeType === "image/webp") return "webp";
  return "png";
}

/** Loads a reference image (a local file path or a `data:` URI) into memory. */
export async function loadReferenceImage(source: string, index: number): Promise<LoadedImage> {
  const match = DATA_URI_RE.exec(source);
  if (match) {
    const [, mimeType, data] = match;
    return { buffer: Buffer.from(data, "base64"), mimeType, filename: `reference-${index}.${extFromMime(mimeType)}` };
  }
  const buffer = await readFile(source);
  const ext = path.extname(source).toLowerCase();
  return { buffer, mimeType: MIME_BY_EXT[ext] ?? "image/png", filename: path.basename(source) };
}
