import assert from "node:assert/strict";
import { test } from "node:test";
import { acquireComfySlot, comfySlotStats } from "../gate.js";

test("the gate runs one job at a time, in order, and hands the slot straight to the next waiter", async () => {
  const order: string[] = [];
  const first = await acquireComfySlot();
  const second = acquireComfySlot().then((release) => { order.push("second"); return release; });
  const third = acquireComfySlot().then((release) => { order.push("third"); return release; });
  await new Promise((resolve) => setImmediate(resolve));
  assert.deepEqual(order, []);
  assert.deepEqual(comfySlotStats(), { active: 1, waiting: 2 });
  first(); first(); // a double release must not free a second slot
  const release2 = await second;
  assert.deepEqual(order, ["second"]);
  release2();
  (await third)();
  assert.deepEqual(comfySlotStats(), { active: 0, waiting: 0 });
});

test("a waiting request that is aborted leaves the line without taking or leaking a slot", async () => {
  const holder = await acquireComfySlot();
  const controller = new AbortController();
  const waiting = acquireComfySlot(controller.signal);
  controller.abort();
  await assert.rejects(waiting, { name: "AbortError" });
  assert.deepEqual(comfySlotStats(), { active: 1, waiting: 0 });
  holder();
  assert.deepEqual(comfySlotStats(), { active: 0, waiting: 0 });
  await assert.rejects(acquireComfySlot(controller.signal), { name: "AbortError" });
});
