import { z } from "zod";

const coordinate = z.number().int().min(0).max(1000);
export const bflBoxSchema = z.tuple([coordinate, coordinate, coordinate, coordinate])
  .superRefine(([top, left, bottom, right], ctx) => {
    if (top >= bottom || left >= right) ctx.addIssue({ code: z.ZodIssueCode.custom, message: "Box must have top < bottom and left < right ([top,left,bottom,right], 0-1000)" });
  });
const element = {
  id: z.string().min(1).max(128).regex(/^[A-Za-z_][A-Za-z0-9_-]*$/, "Use an element identifier such as teapot_1"),
  desc: z.string().min(1).max(4000),
};
const layoutRow = z.object({ ...element, bbox: bflBoxSchema }).strict();
const editRow = z.object({
  ...element,
  from: z.string().regex(/^ref_image_[0-9]$/, "Use ref_image_0 through ref_image_9, or null for a new element").nullable(),
  src_bbox: bflBoxSchema.nullable(),
  tgt_bbox: bflBoxSchema.nullable(),
}).strict();

// These row keys are BFL's documented format, kept verbatim inside its prompt.
// 64 rows is a gateway input bound, not a claimed BFL model limit.
export const bflBoundingBoxesSchema = z.array(z.union([layoutRow, editRow])).max(64).optional()
  .describe("BFL: normalized [top,left,bottom,right] integer boxes, 0-1000. Layout rows: id/bbox/desc. Edit rows: id/from/src_bbox/tgt_bbox/desc. Up to 64 rows, serialized after the prompt; [] leaves it unchanged.");
export type BflBoundingBoxes = NonNullable<z.infer<typeof bflBoundingBoxesSchema>>;

export function validateBflBoundingBoxes(rows: BflBoundingBoxes | undefined, referenceCount: number, ctx: z.RefinementCtx): void {
  const seen = new Set<string>();
  const issue = (index: number, field: string, message: string) => ctx.addIssue({ code: z.ZodIssueCode.custom, path: ["boundingBoxes", index, field], message });
  for (const [index, row] of (rows ?? []).entries()) {
    if (seen.has(row.id)) issue(index, "id", "Each bounding-box element id must be unique");
    seen.add(row.id);
    if ("bbox" in row) {
      if (referenceCount) issue(index, "bbox", "With reference images, use editing rows (from/src_bbox/tgt_bbox)");
      continue;
    }
    if (!referenceCount) issue(index, "from", "Editing rows require at least one reference image");
    if (row.from === null) {
      if (row.src_bbox !== null) issue(index, "src_bbox", "New/replacement elements require from: null and src_bbox: null");
      if (row.tgt_bbox === null) issue(index, "tgt_bbox", "A new/replacement element needs a target box");
    } else {
      if (Number(row.from.slice("ref_image_".length)) >= referenceCount) issue(index, "from", "The source reference index is not present in referenceImages");
      if (row.src_bbox === null) issue(index, "src_bbox", "Keep/move/remove rows require a source box");
    }
  }
}

export function buildBflBoxPrompt(prompt: string, rows?: BflBoundingBoxes): string {
  // Caption/instruction + space + JSON array is BFL's exact documented recipe.
  // Do not introduce an unsupported top-level box parameter in the BFL payload.
  return rows?.length ? `${prompt} ${JSON.stringify(rows)}` : prompt;
}
