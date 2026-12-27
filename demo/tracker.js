// @ts-check
// Gives each hand an ID that lasts. The detector sees every frame afresh and
// sometimes misses, so a track predicts where its hand went and waits for it.
import { SPAWN } from './handnet.js';

/** Units: y runs 0..1 down the picture, x runs 0..aspect, so distances are the same both ways.
 * @typedef {{ x: number, y: number, w: number, h: number, score: number }} Seen
 * @typedef {Seen & { id: number, vx: number, vy: number, hits: number, seenAt: number, trail: [number, number][] }} Track */

const FORGET_AFTER = 0.6; // seconds without a detection
const REACH = 0.3; // furthest a hand can be from its prediction
const TRAIL = 80;

export class HandTracker {
  /** @type {Track[]} */
  tracks = [];
  #nextId = 1;
  #last = 0;

  /** Tracks worth showing: seen at least twice, so a one-off mistake never appears. */
  get shown() {
    return this.tracks.filter((t) => t.hits >= 2);
  }

  /** Match one frame's detections to the tracks, nearest first. @param {Seen[]} seen @param {number} now */
  update(seen, now) {
    const dt = Math.min(Math.max(now - this.#last, 1 / 120), 0.25);
    this.#last = now;
    const pairs = this.tracks.flatMap((track) =>
      seen.map((hand) => ({ track, hand, distance: Math.hypot(hand.x - track.x, hand.y - track.y) })));
    pairs.sort((a, b) => a.distance - b.distance);
    const usedTracks = new Set();
    const usedHands = new Set();
    for (const { track, hand, distance } of pairs) {
      if (distance > REACH || usedTracks.has(track) || usedHands.has(hand)) continue;
      usedTracks.add(track);
      usedHands.add(hand);
      // Alpha-beta filter: correct the position quickly and the speed more cautiously.
      const ex = hand.x - track.x;
      const ey = hand.y - track.y;
      track.x += ex * 0.45;
      track.y += ey * 0.45;
      track.vx += (ex / dt) * 0.08;
      track.vy += (ey / dt) * 0.08;
      track.w += (hand.w - track.w) * 0.3;
      track.h += (hand.h - track.h) * 0.3;
      track.score = hand.score;
      track.seenAt = now;
      track.hits += 1;
      // The line trails behind a little, which irons out the detector's wobble.
      const [tx, ty] = track.trail.at(-1) ?? [track.x, track.y];
      track.trail.push([tx + (track.x - tx) * 0.2, ty + (track.y - ty) * 0.2]);
      if (track.trail.length > TRAIL) track.trail.shift();
    }
    for (const hand of seen) {
      if (usedHands.has(hand) || hand.score < SPAWN) continue;
      this.tracks.push({ ...hand, id: this.#nextId++, vx: 0, vy: 0, hits: 1, seenAt: now, trail: [] });
    }
  }

  /** Move every track on by one drawn frame. @param {number} dt @param {number} now */
  advance(dt, now) {
    this.tracks = this.tracks.filter((t) => now - t.seenAt < FORGET_AFTER);
    for (const t of this.tracks) {
      t.x += t.vx * dt;
      t.y += t.vy * dt;
      if (now - t.seenAt > 0.2) { // unseen for a while: its last speed means less and less
        t.vx *= Math.exp(-8 * dt);
        t.vy *= Math.exp(-8 * dt);
      }
    }
  }

  reset() {
    this.tracks = [];
    this.#nextId = 1;
  }
}
