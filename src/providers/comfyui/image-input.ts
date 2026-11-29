import sharp from "sharp";

/** Shared canvas-alpha / grayscale-mask convention for edit and inpaint. */
export async function normalizeComfyMask(buffer: Buffer, width: number, height: number,
  channel: "auto" | "alpha" | "luminance" = "auto"): Promise<Buffer> {
  const image = await sharp(buffer).rotate().png().toBuffer();
  const metadata = await sharp(image).metadata();
  if (metadata.width !== width || metadata.height !== height) {
    throw new Error(`Mask dimensions must match the oriented source (${width}x${height}); got ${metadata.width}x${metadata.height}`);
  }
  if (channel === "auto") {
    // Inverted canvas masks may have white RGB everywhere; alpha is authoritative.
    const stats = metadata.hasAlpha ? await sharp(image).stats() : undefined;
    channel = stats && stats.channels.at(-1)!.min < 255 ? "alpha" : "luminance";
  }
  if (channel === "alpha" && !metadata.hasAlpha) throw new Error("maskChannel alpha requires a mask with an alpha channel");
  return channel === "alpha"
    ? sharp(image).extractChannel("alpha").raw().toBuffer()
    : sharp(image).removeAlpha().greyscale().raw().toBuffer();
}
