import assert from "node:assert/strict";
import { test } from "node:test";
import { generateImageRequestSchema } from "../../../schemas/generate-image.js";
import { buildBflImagePayload } from "../provider.js";
import { buildBflBoxPrompt } from "../bounding-boxes.js";

const ref = "https://example.com/base.png";
const box = [100, 200, 900, 800];
const layout = { id: "teapot_1", bbox: box, desc: "A red ceramic teapot" };
const keep = { id: "teapot_1", from: "ref_image_0", src_bbox: box, tgt_bbox: box, desc: "A red ceramic teapot" };
const image = (extra: Record<string, unknown> = {}) => ({ provider: "bfl", prompt: "A teapot <teapot_1>", ...extra });

async function payload(extra: Record<string, unknown> = {}) {
  const parsed = generateImageRequestSchema.parse(image(extra));
  if (parsed.provider !== "bfl") throw new Error("Expected BFL");
  return buildBflImagePayload(parsed);
}

test("structured layouts become caption plus the exact JSON table inside prompt, without upstream extra fields", async () => {
  const result = await payload({ boundingBoxes: [layout] });
  assert.ok(String(result.prompt).startsWith(`${image().prompt} `));
  assert.deepEqual(JSON.parse(String(result.prompt).slice(image().prompt.length + 1)), [layout]);
  assert.equal(result.safety_tolerance, 4);
  assert.equal("boundingBoxes" in result, false);
  assert.equal("layout" in result, false);
  assert.equal((await payload()).prompt, image().prompt);
  assert.equal((await payload({ boundingBoxes: [] })).prompt, image().prompt);
  assert.equal(buildBflBoxPrompt("Raw JSON layout prompt"), "Raw JSON layout prompt");
});

test("editing rows serialize keep/move/new/replace/remove operations and all reference indices", async () => {
  const rows = [
    keep,
    { ...keep, id: "move_1", from: "ref_image_1", tgt_bbox: [0, 0, 500, 500] },
    { id: "new_1", from: null, src_bbox: null, tgt_bbox: [500, 500, 1000, 1000], desc: "A green bowl" },
    { ...keep, id: "remove_1", tgt_bbox: null },
  ];
  const result = await payload({ referenceImages: [ref, ref], boundingBoxes: rows });
  assert.ok(String(result.prompt).startsWith(`${image().prompt} `));
  assert.deepEqual(JSON.parse(String(result.prompt).slice(image().prompt.length + 1)), rows);
  assert.deepEqual(result.images, [ref, ref]);
  const last = await payload({ referenceImages: Array(10).fill(ref), boundingBoxes: [{ ...keep, from: "ref_image_9" }] });
  assert.ok(String(last.prompt).includes('"from":"ref_image_9"'));
});

for (const [name, extra] of Object.entries({
  "fractional coordinate": { boundingBoxes: [{ ...layout, bbox: [0.5, 0, 1000, 1000] }] },
  "negative coordinate": { boundingBoxes: [{ ...layout, bbox: [-1, 0, 1000, 1000] }] },
  "coordinate over 1000": { boundingBoxes: [{ ...layout, bbox: [0, 0, 1001, 1000] }] },
  "zero height": { boundingBoxes: [{ ...layout, bbox: [100, 0, 100, 1000] }] },
  "inverted width": { boundingBoxes: [{ ...layout, bbox: [0, 900, 1000, 100] }] },
  "wrong coordinate count": { boundingBoxes: [{ ...layout, bbox: [0, 0, 1000] }] },
  "duplicate id": { boundingBoxes: [layout, layout] },
  "empty description": { boundingBoxes: [{ ...layout, desc: "" }] },
  "ambiguous row shape": { boundingBoxes: [{ ...keep, bbox: box }], referenceImages: [ref] },
  "layout row with reference": { boundingBoxes: [layout], referenceImages: [ref] },
  "editing row without reference": { boundingBoxes: [keep] },
  "missing reference index": { boundingBoxes: [{ ...keep, from: "ref_image_1" }], referenceImages: [ref] },
  "one-based invented reference": { boundingBoxes: [{ ...keep, from: "image_1" }], referenceImages: [ref] },
  "new row with source box": { boundingBoxes: [{ ...keep, from: null }], referenceImages: [ref] },
  "new row without target": { boundingBoxes: [{ ...keep, from: null, src_bbox: null, tgt_bbox: null }], referenceImages: [ref] },
  "source row without source box": { boundingBoxes: [{ ...keep, src_bbox: null }], referenceImages: [ref] },
  "gateway row bound": { boundingBoxes: Array.from({ length: 65 }, (_, i) => ({ ...layout, id: `row_${i}` })) },
})) {
  test(`bounding boxes reject ${name} before billing`, () => {
    assert.equal(generateImageRequestSchema.safeParse(image(extra)).success, false);
  });
}

test("every request sends fixed tolerance 4, even when the field is omitted", async () => {
  assert.equal((await payload()).safety_tolerance, 4);
  assert.equal((await payload({ safetyTolerance: 4 })).safety_tolerance, 4);
  // Even a direct payload-builder caller cannot override the fixed wire value.
  const parsed = generateImageRequestSchema.parse(image());
  if (parsed.provider === "bfl") assert.equal((await buildBflImagePayload({ ...parsed, safetyTolerance: 0 } as any)).safety_tolerance, 4);
});

for (const tolerance of [0, 1, 2, 3, 5, "4"]) {
  test(`caller safety tolerance ${JSON.stringify(tolerance)} is rejected`, () => {
    assert.equal(generateImageRequestSchema.safeParse(image({ safetyTolerance: tolerance })).success, false);
  });
}
