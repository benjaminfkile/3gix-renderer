// Runs the browser's upload Web Worker (web/upload-worker.js,
// client-compute.md sections 2.5 and 2.8) under Node with a fake
// IndexedDB and a fake fetch standing in for the hub and storage, and
// fails unless its queue and retry rules are the native queue's
// (crates/worker/src/upload.rs): SHA-256 of the bytes, the cap with the
// oldest dropped and counted, the queue kept across a restart, nothing
// sent at a compute budget of 0, old builds dropped, links in batches of
// up to 64, at most 4 uploads in flight with exactly the link's headers,
// the stored, refused, and failed answers, the waits between tries, and
// the whole lane held while the links route answers 429.
//
// Usage: node scripts/upload-worker-check.mjs

import { join, dirname } from "node:path";
import { fileURLToPath, pathToFileURL } from "node:url";
import { createHash, webcrypto } from "node:crypto";
import assert from "node:assert/strict";

const root = join(dirname(fileURLToPath(import.meta.url)), "..");
const w = await import(pathToFileURL(join(root, "web/upload-worker.js")).href);

const sha = (b) => createHash("sha256").update(new Uint8Array(b)).digest("hex");

/** A fake IndexedDB: the calls web/upload-worker.js makes, asynchronous. */
function fakeIndexedDB() {
    const dbs = new Map();
    const later = (f) => setTimeout(f, 0);
    function handle(db) {
        return {
            createObjectStore(name, opts = {}) {
                db.set(name, { opts, data: new Map(), next: 1 });
            },
            transaction(names, _mode) {
                const t = { error: null };
                let pending = 0;
                let finished = false;
                const settle = () =>
                    later(() => {
                        if (pending === 0 && !finished) {
                            finished = true;
                            t.oncomplete?.();
                        }
                    });
                const request = (fn) => {
                    const r = {};
                    pending++;
                    later(() => {
                        try {
                            r.result = fn();
                        } catch (e) {
                            r.error = e;
                            t.error = e;
                            pending--;
                            r.onerror?.();
                            finished = true;
                            t.onabort?.();
                            return;
                        }
                        r.onsuccess?.();
                        pending--;
                        settle();
                    });
                    return r;
                };
                t.objectStore = (name) => {
                    assert.ok(names.includes(name), `store ${name} is not in the transaction`);
                    const s = db.get(name);
                    const keyOf = (value, key) => {
                        if (s.opts.keyPath) {
                            key = value[s.opts.keyPath];
                            if (key === undefined && s.opts.autoIncrement) {
                                key = s.next++;
                                value[s.opts.keyPath] = key;
                            }
                        }
                        if (typeof key === "number") s.next = Math.max(s.next, key + 1);
                        return key;
                    };
                    return {
                        add(v, k) {
                            return request(() => {
                                const value = structuredClone(v);
                                const key = keyOf(value, k);
                                if (s.data.has(key)) throw new Error("ConstraintError");
                                s.data.set(key, value);
                                return key;
                            });
                        },
                        put(v, k) {
                            return request(() => {
                                const value = structuredClone(v);
                                const key = keyOf(value, k);
                                s.data.set(key, value);
                                return key;
                            });
                        },
                        get(k) {
                            return request(() => structuredClone(s.data.get(k)));
                        },
                        getAll() {
                            return request(() =>
                                [...s.data.keys()].sort((a, b) => a - b).map((k) => structuredClone(s.data.get(k))),
                            );
                        },
                        delete(k) {
                            return request(() => {
                                s.data.delete(k);
                            });
                        },
                    };
                };
                settle();
                return t;
            },
        };
    }
    return {
        open(name, _version) {
            const req = {};
            later(() => {
                let db = dbs.get(name);
                const fresh = !db;
                if (fresh) {
                    db = new Map();
                    dbs.set(name, db);
                }
                req.result = handle(db);
                if (fresh) req.onupgradeneeded?.();
                req.onsuccess?.();
            });
            return req;
        },
    };
}

/**
 * A fake hub and storage behind `fetch`. `answer(section)` decides each
 * links result ("link" by default); `putStatus(url)` storage's status.
 */
function fakeNet() {
    const net = {
        calls: [],
        puts: [],
        reports: [],
        linkBatches: [],
        inFlight: 0,
        mostInFlight: 0,
        linksStatus: 200,
        retryAfter: null,
        answer: (s) => ({ address: s.address, result: "link", url: `https://storage.test/staging/${s.address}`, headers: { "x-test-sha256": s.sha256 } }),
        putStatus: () => 200,
    };
    net.fetch = async (url, init) => {
        net.calls.push({ url, init });
        if (net.offline) throw new TypeError("failed to fetch");
        if (url.endsWith("/upload-links")) {
            assert.equal(init.method, "POST");
            assert.equal(init.headers["X-API-Key"], "test-key");
            const body = JSON.parse(init.body);
            net.linkBatches.push({ url, sections: body.sections });
            if (net.linksStatus !== 200) {
                const headers = new Map(net.retryAfter === null ? [] : [["Retry-After", net.retryAfter]]);
                return { status: net.linksStatus, headers, json: async () => ({}) };
            }
            return { status: 200, json: async () => ({ results: body.sections.map(net.answer) }) };
        }
        if (url.endsWith("/check")) {
            net.reports.push({ url, headers: init.headers, body: JSON.parse(init.body) });
            return { status: 202, json: async () => ({ result: "disputed" }) };
        }
        assert.equal(init.method, "PUT");
        net.inFlight++;
        net.mostInFlight = Math.max(net.mostInFlight, net.inFlight);
        await new Promise((r) => setTimeout(r, 5));
        net.inFlight--;
        net.puts.push({ url, headers: init.headers, bytes: new Uint8Array(init.body) });
        return { status: net.putStatus(url) };
    };
    return net;
}

let t = 1_000_000;
const now = () => t;

function section(i, size, buildId = "b1", extra = {}) {
    const bytes = new Uint8Array(size).fill(i).buffer;
    return {
        op: "section",
        address: i.toString(16).padStart(64, "0"),
        layer: "layer",
        key: `4-1-2-3-${i}`,
        spanIndex: 0,
        inputsSha256: null,
        buildId,
        bytes,
        ...extra,
    };
}

const config = (budget, buildId = "b1") => ({ op: "config", hub: "https://hub.test/", apiKey: "test-key", space: "s", buildId, budget });

async function make(idb, net, cap) {
    const store = await w.openStore(idb);
    return w.createUploader({ store, fetch: net.fetch, subtle: webcrypto.subtle, now, cap });
}

let passed = 0;
async function check(name, f) {
    await f();
    passed++;
    console.log(`ok ${name}`);
}

await check("backoff doubles up to five minutes", () => {
    const waits = Array.from({ length: 10 }, (_, i) => w.backoffMs(i + 1));
    assert.deepEqual(waits.slice(0, 4), [2_000, 4_000, 8_000, 16_000]);
    assert.equal(waits[9], w.MAX_RETRY_MS);
    assert.equal(w.QUEUE_BYTES, 256_000_000);
    assert.equal(w.LINK_BATCH, 64);
    assert.equal(w.MAX_IN_FLIGHT, 4);
});

await check("a full queue drops its oldest, counts it, and survives a restart", async () => {
    const idb = fakeIndexedDB();
    const net = fakeNet();
    const u = await make(idb, net, 20);
    await u.handle(config(0));
    for (const i of [1, 2, 3]) await u.handle(section(i, 10));
    await u.handle(section(4, 30));
    const s = u.stats();
    assert.equal(s.uploadsOffered, 3);
    assert.equal(s.uploadsDroppedFull, 2);
    assert.equal(s.uploadsQueued, 2);
    assert.equal(s.uploadsQueuedBytes, 20);
    const entries = u.entries();
    assert.deepEqual(entries.map((e) => e.key), ["4-1-2-3-2", "4-1-2-3-3"]);
    assert.equal(entries[0].sha256, sha(new Uint8Array(10).fill(2)));
    assert.equal(net.calls.length, 0, "nothing is sent at a compute budget of 0");
    // The tab closes; a new worker on the same database finds the queue.
    const again = await make(idb, fakeNet(), 20);
    assert.deepEqual(again.entries().map((e) => e.key), ["4-1-2-3-2", "4-1-2-3-3"]);
    assert.equal(again.stats().uploadsQueued, 2);
});

await check("links in batches of 64, four in flight, exactly the link's headers", async () => {
    const net = fakeNet();
    const u = await make(fakeIndexedDB(), net, w.QUEUE_BYTES);
    await u.handle(config(0));
    for (let i = 1; i <= 70; i++) await u.handle(section(i, 8));
    await u.handle({ op: "budget", budget: 1 });
    await u.pump();
    assert.deepEqual(net.linkBatches.map((b) => b.sections.length), [64, 6]);
    assert.equal(net.linkBatches[0].url, "https://hub.test/space/s/build/b1/upload-links");
    const first = net.linkBatches[0].sections[0];
    assert.deepEqual(Object.keys(first).sort(), ["address", "key", "layer", "sha256", "spanIndex"]);
    assert.equal(net.puts.length, 70);
    assert.equal(net.mostInFlight, 4);
    const p = net.puts.find((x) => x.url.endsWith("1".padStart(64, "0")));
    assert.deepEqual(p.headers, { "x-test-sha256": sha(new Uint8Array(8).fill(1)) });
    assert.deepEqual([...p.bytes], new Array(8).fill(1));
    const s = u.stats();
    assert.equal(s.uploadsSent, 70);
    assert.equal(s.linkRequests, 2);
    assert.equal(s.uploadsQueued, 0);
});

await check("old builds are dropped before sending", async () => {
    const net = fakeNet();
    const u = await make(fakeIndexedDB(), net, w.QUEUE_BYTES);
    await u.handle(config(0, "old"));
    await u.handle(section(1, 4, "old"));
    await u.handle(section(2, 4, "new"));
    await u.handle({ op: "build", buildId: "new" });
    await u.handle({ op: "budget", budget: 1 });
    assert.equal(u.stats().uploadsDroppedBuild, 1);
    assert.equal(net.linkBatches.length, 1);
    assert.equal(net.linkBatches[0].url, "https://hub.test/space/s/build/new/upload-links");
    assert.deepEqual(net.linkBatches[0].sections.map((x) => x.key), ["4-1-2-3-2"]);
});

await check("stored, refused, and failed answers, and the waits between tries", async () => {
    const net = fakeNet();
    const u = await make(fakeIndexedDB(), net, w.QUEUE_BYTES);
    await u.handle(config(0));
    const inputs = "ab".repeat(32);
    for (let i = 1; i <= 5; i++) await u.handle(section(i, 4, "b1", i === 2 ? { inputsSha256: inputs } : {}));
    net.answer = (s) => {
        switch (s.key) {
            case "4-1-2-3-1":
                return { address: s.address, result: "stored", sha256: "00".repeat(32) };
            case "4-1-2-3-2":
                return { address: s.address, result: "refused", status: 409 };
            case "4-1-2-3-3":
                return { address: s.address, result: "refused", status: 500 };
            default:
                return { address: s.address, result: "link", url: `https://storage.test/${s.key}`, headers: {} };
        }
    };
    net.putStatus = (url) => (url.endsWith("-5") ? 403 : 200);
    await u.handle({ op: "budget", budget: 1 });
    assert.equal(net.linkBatches[0].sections[1].inputsSha256, inputs);
    assert.equal(net.reports.length, 1, "a stored answer with another hash is reported");
    const r = net.reports[0];
    assert.equal(r.url, `https://hub.test/space/s/build/b1/section/${"1".padStart(64, "0")}/check`);
    assert.equal(r.headers["X-Key"], "4-1-2-3-1");
    assert.equal(r.headers["X-Span-Index"], "0");
    assert.equal(r.body.sha256, sha(new Uint8Array(4).fill(1)));
    let s = u.stats();
    assert.equal(s.uploadsAlreadyStored, 1);
    assert.equal(s.uploadsRefused, 1);
    assert.equal(s.inputsConflicts, 1);
    assert.equal(s.uploadsSent, 1);
    assert.equal(s.uploadsRetried, 2);
    assert.deepEqual(u.entries().map((e) => [e.key, e.tries, e.nextTryUtcMs]), [
        ["4-1-2-3-3", 1, t + 2_000],
        ["4-1-2-3-5", 1, t + 2_000],
    ]);
    // Not due yet: nothing is asked.
    await u.pump();
    assert.equal(net.linkBatches.length, 1);
    // Due: a 429 for the whole request holds the lane and counts no try.
    t += 2_000;
    net.linksStatus = 429;
    await u.pump();
    assert.equal(net.linkBatches.length, 2);
    assert.deepEqual(u.entries().map((e) => [e.tries, e.nextTryUtcMs]), [
        [1, t],
        [1, t],
    ]);
    assert.equal(u.stats().uploadLinkHolds, 1);
    assert.equal(u.stats().uploadsRetried, 2);
    // Held for 2 seconds: nothing is asked although both are due.
    t += 1_999;
    await u.pump();
    assert.equal(net.linkBatches.length, 2);
    // A network failure is a failed try.
    t += 1;
    net.linksStatus = 200;
    net.offline = true;
    await u.pump();
    assert.deepEqual(u.entries().map((e) => [e.tries, e.nextTryUtcMs]), [
        [2, t + 4_000],
        [2, t + 4_000],
    ]);
    // Then both go.
    t += 4_000;
    net.offline = false;
    net.answer = (x) => ({ address: x.address, result: "link", url: `https://storage.test/${x.key}`, headers: {} });
    net.putStatus = () => 200;
    await u.pump();
    s = u.stats();
    assert.equal(s.uploadsSent, 3);
    assert.equal(s.uploadsQueued, 0);
});

await check("429 for 20 s holds the whole lane, then everything is sent", async () => {
    const net = fakeNet();
    const u = await make(fakeIndexedDB(), net, w.QUEUE_BYTES);
    await u.handle(config(1));
    net.linksStatus = 429;
    const start = t;
    // A new section every 100 ms for 20 s, each due at once, and the
    // worker's once-a-second pump.
    for (let i = 1; i <= 200; i++) {
        t += 100;
        await u.handle(section(i, 4));
        if (i % 10 === 0) await u.pump();
    }
    assert.equal(t - start, 20_000);
    const during = net.linkBatches.length;
    console.log(`  links requests during 20 s of 429: ${during}`);
    assert.ok(during <= 6, `at most a handful of links requests: ${during}`);
    let s = u.stats();
    assert.equal(s.uploadLinkHolds, during);
    assert.equal(s.uploadsRetried, 0, "a 429 counts no try");
    assert.equal(s.uploadsSent, 0);
    // Links again: the hold runs out and the lane sends everything.
    net.linksStatus = 200;
    for (let i = 0; i < 60 && u.stats().uploadsQueued > 0; i++) {
        t += 1_000;
        await u.pump();
    }
    s = u.stats();
    assert.equal(s.uploadsSent, 200);
    assert.equal(s.uploadsQueued, 0);
    assert.equal(s.uploadsRetried, 0);
});

await check("Retry-After sets the hold, and an answer that is not 429 clears it", async () => {
    const net = fakeNet();
    const u = await make(fakeIndexedDB(), net, w.QUEUE_BYTES);
    await u.handle(config(0));
    await u.handle(section(1, 4));
    net.linksStatus = 429;
    net.retryAfter = "7";
    await u.handle({ op: "budget", budget: 1 });
    assert.equal(net.linkBatches.length, 1);
    t += 6_999;
    await u.pump();
    assert.equal(net.linkBatches.length, 1, "held for the Retry-After");
    t += 1;
    net.retryAfter = null;
    await u.pump();
    assert.equal(net.linkBatches.length, 2);
    // The second 429 in a row without Retry-After: 4 seconds.
    t += 3_999;
    await u.pump();
    assert.equal(net.linkBatches.length, 2);
    t += 1;
    net.linksStatus = 200;
    await u.pump();
    assert.equal(u.stats().uploadsSent, 1);
    // Cleared: the next 429 holds 2 seconds again.
    net.linksStatus = 429;
    await u.handle(section(2, 4));
    t += 1_999;
    await u.pump();
    assert.equal(net.linkBatches.length, 4);
    t += 1;
    net.linksStatus = 200;
    await u.pump();
    assert.equal(u.stats().uploadsSent, 2);
    assert.equal(w.retryAfterMs(" 3 "), 3_000);
    assert.equal(w.retryAfterMs("soon"), null);
});

await check("budget 0 between the links and the upload sends nothing", async () => {
    const net = fakeNet();
    const u = await make(fakeIndexedDB(), net, w.QUEUE_BYTES);
    await u.handle(config(1));
    net.answer = (s) => {
        u.handle({ op: "budget", budget: 0 });
        return { address: s.address, result: "link", url: "https://storage.test/x", headers: {} };
    };
    await u.handle(section(1, 4));
    assert.equal(net.puts.length, 0);
    assert.equal(u.stats().uploadsQueued, 1);
    assert.equal(u.entries()[0].tries, 0, "released without counting a try");
});

console.log(`upload worker ok (${passed} checks)`);
