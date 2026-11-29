import sharp from "sharp";
import { loadReferenceImage } from "../shared/load-image.js";
import type { ComfyuiImageRequest } from "./schema.js";
import { normalizeComfyMask } from "./image-input.js";

interface CropRect { left: number; top: number; width: number; height: number }
interface Bounds { minX: number; minY: number; maxX: number; maxY: number }
export interface PreparedMaskedEdit {
  sourcePixels: Buffer;
  width: number;
  height: number;
  crop: CropRect;
  maskPixels: Buffer;
  sourceCrop: Buffer;
  processingMask: Buffer;
  processingWidth: number;
  processingHeight: number;
}

function maskBounds(mask: Buffer, width: number, height: number): Bounds {
  let minX = width, minY = height, maxX = -1, maxY = -1;
  for (let y = 0; y < height; y++) {
    for (let x = 0; x < width; x++) {
      if (mask[y * width + x] === 0) continue;
      minX = Math.min(minX, x); minY = Math.min(minY, y);
      maxX = Math.max(maxX, x); maxY = Math.max(maxY, y);
    }
  }
  if (maxX < 0) throw new Error("Local edit mask is empty; select a region to edit");
  return { minX, minY, maxX, maxY };
}

/** Padded square window, without resizing the entire source. */
function cropRect(bounds: Bounds, width: number, height: number, feather: number, paddingRatio: number): CropRect {
  const span = Math.max(bounds.maxX - bounds.minX + 1, bounds.maxY - bounds.minY + 1);
  const padding = Math.max(Math.round(Math.max(1, feather) * 3.5), Math.round(span * paddingRatio));
  const size = Math.max(512, Math.ceil((span + 2 * padding) / 16) * 16);
  const cx = Math.round((bounds.minX + bounds.maxX) / 2), cy = Math.round((bounds.minY + bounds.maxY) / 2);
  return {
    left: Math.max(0, Math.min(width - size, cx - size / 2)),
    top: Math.max(0, Math.min(height - size, cy - size / 2)),
    width: Math.min(size, width), height: Math.min(size, height),
  };
}

/** All decode, crop, mask normalization and resizing happen in gateway memory. */
export async function prepareMaskedEdit(input: ComfyuiImageRequest): Promise<PreparedMaskedEdit> {
  if (!input.referenceImages?.length || input.referenceImages.length > 2) {
    throw new Error("qwen21-edit requires a base image and at most one extra reference");
  }
  const [source, mask] = await Promise.all([
    loadReferenceImage(input.referenceImages[0], 0), input.mask ? loadReferenceImage(input.mask, 1) : undefined,
  ]);
  // Masks refer to the displayed, EXIF-oriented source. Normalize to 8-bit sRGB
  // once; retain these full-size pixels so alignment never moves source content.
  const decoded = await sharp(source.buffer).rotate().toColourspace("srgb").ensureAlpha().raw().toBuffer({ resolveWithObject: true });
  const { width, height } = decoded.info;
  const fullMask = mask ? await normalizeComfyMask(mask.buffer, width, height, input.maskChannel) : Buffer.alloc(width * height, 255);
  const crop = cropRect(maskBounds(fullMask, width, height), width, height, input.feather ?? 8, input.cropPadding ?? 0.35);
  const maskPixels = Buffer.alloc(crop.width * crop.height);
  for (let y = 0; y < crop.height; y++) {
    fullMask.copy(maskPixels, y * crop.width, (crop.top + y) * width + crop.left, (crop.top + y) * width + crop.left + crop.width);
  }
  // Keep the edit crop within 1K on each edge, and align only this model
  // input to Qwen's 32px grid. Never resize the canvas.
  const scale = Math.min(1, 1024 / Math.max(crop.width, crop.height));
  const alignment = 32;
  const processingWidth = Math.max(alignment, Math.floor(crop.width * scale / alignment) * alignment);
  const processingHeight = Math.max(alignment, Math.floor(crop.height * scale / alignment) * alignment);
  const [sourceCrop, processingMask] = await Promise.all([
    sharp(decoded.data, { raw: { width, height, channels: 4 } }).extract(crop)
      .resize(processingWidth, processingHeight, { fit: "fill" }).png().toBuffer(),
    sharp(maskPixels, { raw: { width: crop.width, height: crop.height, channels: 1 } })
      .resize(processingWidth, processingHeight, { fit: "fill" }).png().toBuffer(),
  ]);
  return { sourcePixels: decoded.data, width, height, crop, maskPixels, sourceCrop, processingMask, processingWidth, processingHeight };
}

// O(width*height) chamfer distance transform, used to grow and
// feather the selection without Gaussian tails changing distant source pixels.
function distanceToOutside(binary: Uint8Array, width: number, height: number): Float32Array {
  const dist = new Float32Array(binary.length);
  for (let i = 0; i < dist.length; i++) dist[i] = binary[i] ? 1e9 : 0;
  for (let y = 0; y < height; y++) {
    for (let x = 0; x < width; x++) {
      const i = y * width + x;
      if (!binary[i]) continue;
      let d = dist[i];
      if (x > 0) d = Math.min(d, dist[i - 1] + 1);
      if (y > 0) d = Math.min(d, dist[i - width] + 1);
      if (x > 0 && y > 0) d = Math.min(d, dist[i - width - 1] + 1.4142);
      if (x < width - 1 && y > 0) d = Math.min(d, dist[i - width + 1] + 1.4142);
      dist[i] = d;
    }
  }
  for (let y = height - 1; y >= 0; y--) {
    for (let x = width - 1; x >= 0; x--) {
      const i = y * width + x;
      if (!binary[i]) continue;
      let d = dist[i];
      if (x < width - 1) d = Math.min(d, dist[i + 1] + 1);
      if (y < height - 1) d = Math.min(d, dist[i + width] + 1);
      if (x < width - 1 && y < height - 1) d = Math.min(d, dist[i + width + 1] + 1.4142);
      if (x > 0 && y < height - 1) d = Math.min(d, dist[i + width - 1] + 1.4142);
      dist[i] = d;
    }
  }
  return dist;
}

function featherWeights(mask: Buffer, width: number, height: number, feather: number): Buffer {
  if (feather === 0) return mask;
  const binary = Uint8Array.from(mask, (value) => value > 0 ? 1 : 0);
  const outside = Uint8Array.from(binary, (value) => value ? 0 : 1);
  const toMask = distanceToOutside(outside, width, height);
  const grown = Uint8Array.from(binary, (value, i) => value || toMask[i] <= feather ? 1 : 0);
  const inward = distanceToOutside(grown, width, height);
  return Buffer.from(grown.map((value, i) => {
    const t = value ? Math.min(1, inward[i] / feather) : 0;
    return Math.round(t * t * (3 - 2 * t) * 255);
  }));
}

/** Return the original-size canvas, never the raw generated crop. */
export async function stitchMaskedEdit(edit: PreparedMaskedEdit, generated: Buffer, feather: number): Promise<Buffer> {
  const generatedMetadata = await sharp(generated).metadata();
  if (generatedMetadata.width !== edit.processingWidth || generatedMetadata.height !== edit.processingHeight) {
    throw new Error(`Local edit returned unexpected crop dimensions ${generatedMetadata.width}x${generatedMetadata.height}; expected ${edit.processingWidth}x${edit.processingHeight}`);
  }
  const { crop, width, height } = edit;
  const result = await sharp(generated).resize(crop.width, crop.height, { fit: "fill" })
    .toColourspace("srgb").ensureAlpha().raw().toBuffer();
  const alpha = featherWeights(edit.maskPixels, crop.width, crop.height, feather);
  // Bounded channel-mean correction, sampled only in the seam band.
  const sourceMean = [0, 0, 0], resultMean = [0, 0, 0];
  let samples = 0;
  for (let y = 0; y < crop.height; y++) {
    for (let x = 0; x < crop.width; x++) {
      const i = y * crop.width + x;
      if (alpha[i] < 20 || alpha[i] > 80) continue;
      const sourceOffset = ((crop.top + y) * width + crop.left + x) * 4;
      if (result[i * 4 + 3] === 0 || edit.sourcePixels[sourceOffset + 3] === 0) continue;
      for (let c = 0; c < 3; c++) { sourceMean[c] += edit.sourcePixels[sourceOffset + c]; resultMean[c] += result[i * 4 + c]; }
      samples++;
    }
  }
  const correction = sourceMean.map((sum, c) => samples > 20 && feather > 0
    ? Math.max(0.88, Math.min(1.12, (sum / samples + 1) / (resultMean[c] / samples + 1))) : 1);
  const pixels = Buffer.from(edit.sourcePixels);
  for (let y = 0; y < crop.height; y++) {
    for (let x = 0; x < crop.width; x++) {
      const i = y * crop.width + x, sourceOffset = ((crop.top + y) * width + crop.left + x) * 4;
      const a = alpha[i] / 255 * result[i * 4 + 3] / 255;
      if (a === 0) continue; // Exact preservation, including transparent RGB.
      const sourceAlpha = pixels[sourceOffset + 3] / 255, outputAlpha = a + sourceAlpha * (1 - a);
      for (let c = 0; c < 3; c++) {
        const corrected = Math.min(255, Math.round(result[i * 4 + c] * correction[c]));
        pixels[sourceOffset + c] = Math.round((corrected * a + pixels[sourceOffset + c] * sourceAlpha * (1 - a)) / outputAlpha);
      }
      pixels[sourceOffset + 3] = Math.round(outputAlpha * 255);
    }
  }
  return sharp(pixels, { raw: { width, height, channels: 4 } }).png().toBuffer();
}
