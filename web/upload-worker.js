// The client's upload Web Worker (client-compute.md sections 2.5 and 2.8):
// the browser's upload queue, kept in IndexedDB, hashed and sent entirely
// off the page's thread. Started by the renderer's web build
// (crates/renderer/src/web/upload.rs) as a module worker, next to the
// module worker. It imports nothing.
//
// Messages in:
//   { op: "config", hub, apiKey, space, buildId, budget }
//       the hub's base URL, the API key, the space, the active build, and
//       the compute budget (0: nothing is sent)
//   { op: "build", buildId }      the active build changed
//   { op: "budget", budget }      the compute budget changed
//   { op: "section", address, layer, key, spanIndex, inputsSha256,
//     buildId, bytes }
//       a computed section of a shared layer; bytes is an ArrayBuffer
//       transferred by the page, the hex fields are lowercase hex and
//       inputsSha256 is null for a layer without inputs
// Messages out, once a second:
//   { op: "stats", stats }  the counters (COUNTERS below)
//
// The queue: SHA-256 with crypto.subtle.digest; each entry's metadata and
// bytes in IndexedDB, so the queue survives a reload and a closed tab;
// at most QUEUE_BYTES, the oldest entry not being sent dropped (and
// counted) to make room; entries of a build that is no longer active
// dropped before sending; nothing sent at a compute budget of 0. Links in
// batches of up to LINK_BATCH entries due now, all of one build, then
// PUT url with exactly the link's headers, at most MAX_IN_FLIGHT at once.
// stored: done (a different hash is reported through the check route);
// refused with 400, 403, or 409: dropped; anything else, a failed or
// timed out PUT, or a network failure: tried again after 2, 4, 8 seconds
// and so on up to 5 minutes. A 429 from the links route is the key's
// limit, not a section's: the batch goes back without counting a try and
// the whole lane holds, asking for no links until the hold ends: 2
// seconds, doubling with each 429 in a row up to 5 minutes, or the hub's
// Retry-After (at least MIN_RETRY_AFTER_MS) when it sends one; the first
// answer that is not 429 clears it. The same rules as the native queue
// (crates/worker/src/upload.rs, LinkHold).
//
// The logic is createUploader, exported so scripts/upload-worker-check.mjs
// can run it under Node with a fake IndexedDB and a fake fetch.

/** The queue's cap in a browser, bytes (section 2.5: 256 MB). */
export const QUEUE_BYTES = 256_000_000;
/** Most sections one links request asks for (section 2.5). */
export const LINK_BATCH = 64;
/** Most uploads in flight at once (section 2.8). */
export const MAX_IN_FLIGHT = 4;
/** The wait after the first failed try, milliseconds. */
export const FIRST_RETRY_MS = 2_000;
/** The longest wait between tries, milliseconds (5 minutes). */
export const MAX_RETRY_MS = 300_000;
/** The shortest hold a Retry-After header sets, milliseconds. */
export const MIN_RETRY_AFTER_MS = 1_000;
/** The longest one PUT may take, milliseconds, as natively. */
export const PUT_TIMEOUT_MS = 120_000;
/** How often the counters go to the page, milliseconds. */
export const STATS_MS = 1_000;
/** The IndexedDB database of the queue. */
export const DB_NAME = "gx-upload-queue";

/** The counters, named as the native ones (crates/worker/src/stats.rs). */
export const COUNTERS = [
    "uploadsQueued",
    "uploadsQueuedBytes",
    "uploadsOffered",
    "uploadsSent",
    "uploadsAlreadyStored",
    "uploadsRefused",
    "uploadsDroppedFull",
    "uploadsDroppedBuild",
    "uploadsRetried",
    "linkRequests",
    "uploadLinkHolds",
    "inputsConflicts",
];

/** The wait before the next try after `tries` failed ones. */
export function backoffMs(tries) {
    const shift = Math.min(Math.max(tries - 1, 0), 20);
    return Math.min(FIRST_RETRY_MS * 2 ** shift, MAX_RETRY_MS);
}

/** A Retry-After header's delay in seconds as milliseconds, or null. */
export function retryAfterMs(value) {
    if (typeof value !== "string" || !/^\s*\d+\s*$/.test(value)) return null;
    return Number(value.trim()) * 1_000;
}

function hex(buffer) {
    return Array.from(new Uint8Array(buffer), (b) => b.toString(16).padStart(2, "0")).join("");
}

function done(request) {
    return new Promise((resolve, reject) => {
        request.onsuccess = () => resolve(request.result);
        request.onerror = () => reject(request.error);
    });
}

/**
 * The queue's store in IndexedDB: metadata in "meta" (key "seq", counted
 * up by the database so two tabs never share one) and bytes in "bytes"
 * under the same key, so loading reads no bytes.
 */
export async function openStore(idb) {
    const open = idb.open(DB_NAME, 1);
    open.onupgradeneeded = () => {
        open.result.createObjectStore("meta", { keyPath: "seq", autoIncrement: true });
        open.result.createObjectStore("bytes");
    };
    const db = await done(open);
    const tx = (mode, run) =>
        new Promise((resolve, reject) => {
            const t = db.transaction(["meta", "bytes"], mode);
            let out;
            t.oncomplete = () => resolve(out);
            t.onerror = () => reject(t.error);
            t.onabort = () => reject(t.error);
            out = run(t.objectStore("meta"), t.objectStore("bytes"));
        });
    return {
        /** Every entry's metadata. */
        async load() {
            let all = [];
            await tx("readonly", (meta) => {
                const r = meta.getAll();
                r.onsuccess = () => (all = r.result);
            });
            return all;
        },
        /** Stores a new entry; returns it with its seq. */
        async put(entry, bytes) {
            let stored = null;
            await tx("readwrite", (meta, data) => {
                const r = meta.add(entry);
                r.onsuccess = () => {
                    stored = { ...entry, seq: r.result };
                    data.put(bytes, r.result);
                };
            });
            return stored;
        },
        /** Replaces an entry's metadata. */
        async update(entry) {
            await tx("readwrite", (meta) => meta.put(entry));
        },
        /** An entry's bytes, or undefined. */
        async bytes(seq) {
            let out;
            await tx("readonly", (_, data) => {
                const r = data.get(seq);
                r.onsuccess = () => (out = r.result);
            });
            return out;
        },
        /** Removes an entry. */
        async remove(seq) {
            await tx("readwrite", (meta, data) => {
                meta.delete(seq);
                data.delete(seq);
            });
        },
    };
}

/**
 * A store in memory, for a page where IndexedDB cannot be opened: the
 * queue then does not survive a reload.
 */
export function memoryStore() {
    const meta = new Map();
    const data = new Map();
    let next = 1;
    return {
        async load() {
            return [...meta.values()].map((m) => ({ ...m }));
        },
        async put(entry, bytes) {
            const stored = { ...entry, seq: next++ };
            meta.set(stored.seq, { ...stored });
            data.set(stored.seq, bytes);
            return stored;
        },
        async update(entry) {
            meta.set(entry.seq, { ...entry });
        },
        async bytes(seq) {
            return data.get(seq);
        },
        async remove(seq) {
            meta.delete(seq);
            data.delete(seq);
        },
    };
}

/**
 * The upload queue and its sender over `store` (openStore), sending with
 * `fetch`, hashing with `subtle`, reading the time from `now`
 * (milliseconds since the Unix epoch).
 */
export async function createUploader({ store, fetch, subtle, now, cap = QUEUE_BYTES }) {
    const counts = Object.fromEntries(COUNTERS.map((c) => [c, 0]));
    const entries = new Map();
    for (const m of await store.load()) {
        entries.set(m.seq, m);
    }
    const taken = new Set();
    let config = null;
    let budget = 1;
    let linking = false;
    let inFlight = 0;
    const slotWaiters = [];
    // The lane's hold after 429 from the links route: 429s in a row, and
    // the hold's end (UTC milliseconds).
    let limitedInARow = 0;
    let heldUntil = 0;
    // Pushes in order, so the oldest entry is the first queued.
    let pushing = Promise.resolve();

    const bytesQueued = () => [...entries.values()].reduce((s, m) => s + m.size, 0);
    const oldestFirst = () => [...entries.values()].sort((a, b) => a.seq - b.seq);
    const publish = () => {
        counts.uploadsQueued = entries.size;
        counts.uploadsQueuedBytes = bytesQueued();
    };
    publish();

    async function forget(seq) {
        entries.delete(seq);
        taken.delete(seq);
        publish();
        await store.remove(seq);
    }

    async function push(msg) {
        const bytes = msg.bytes;
        const size = bytes.byteLength;
        const sha256 = hex(await subtle.digest("SHA-256", bytes));
        if (size > cap) {
            counts.uploadsDroppedFull += 1;
            return;
        }
        for (const m of oldestFirst()) {
            if (bytesQueued() + size <= cap) break;
            if (taken.has(m.seq)) continue;
            await forget(m.seq);
            counts.uploadsDroppedFull += 1;
        }
        if (bytesQueued() + size > cap) {
            counts.uploadsDroppedFull += 1;
            return;
        }
        const entry = {
            address: msg.address,
            layer: msg.layer,
            key: msg.key,
            spanIndex: msg.spanIndex,
            sha256,
            inputsSha256: msg.inputsSha256 ?? null,
            buildId: msg.buildId,
            tries: 0,
            nextTryUtcMs: now(),
            size,
        };
        let stored;
        try {
            stored = await store.put(entry, bytes);
        } catch (e) {
            console.warn(`gx-renderer: could not queue a section for upload: ${e}`);
            counts.uploadsDroppedFull += 1;
            return;
        }
        entries.set(stored.seq, stored);
        counts.uploadsOffered += 1;
        publish();
    }

    async function finish(seq, outcome, status) {
        if (outcome === "retry") {
            taken.delete(seq);
            const m = entries.get(seq);
            if (m) {
                m.tries += 1;
                m.nextTryUtcMs = now() + backoffMs(m.tries);
                counts.uploadsRetried += 1;
                await store.update(m);
            }
            return;
        }
        if (outcome === "sent") counts.uploadsSent += 1;
        if (outcome === "stored") counts.uploadsAlreadyStored += 1;
        if (outcome === "refused") {
            counts.uploadsRefused += 1;
            if (status === 409) counts.inputsConflicts += 1;
        }
        await forget(seq);
    }

    async function dropOtherBuilds() {
        for (const m of oldestFirst()) {
            if (m.buildId !== config.buildId && !taken.has(m.seq)) {
                await forget(m.seq);
                counts.uploadsDroppedBuild += 1;
            }
        }
    }

    function takeDue() {
        const t = now();
        const out = [];
        for (const m of oldestFirst()) {
            if (out.length >= LINK_BATCH) break;
            if (taken.has(m.seq) || m.nextTryUtcMs > t) continue;
            if (out.length > 0 && out[0].buildId !== m.buildId) continue;
            out.push(m);
        }
        for (const m of out) taken.add(m.seq);
        return out;
    }

    const space = () => `${config.hub.replace(/\/+$/, "")}/space/${config.space}`;
    const apiHeaders = () => ({ "X-API-Key": config.apiKey, "Content-Type": "application/json" });

    async function slot() {
        while (inFlight >= MAX_IN_FLIGHT) {
            await new Promise((resolve) => slotWaiters.push(resolve));
        }
        inFlight += 1;
    }

    function release() {
        inFlight -= 1;
        const next = slotWaiters.shift();
        if (next) next();
    }

    async function report(build, m) {
        const headers = { ...apiHeaders(), "X-Layer": m.layer, "X-Key": m.key, "X-Span-Index": String(m.spanIndex) };
        if (m.inputsSha256) headers["X-Inputs-Sha256"] = m.inputsSha256;
        try {
            await fetch(`${space()}/build/${build}/section/${m.address}/check`, {
                method: "POST",
                headers,
                body: JSON.stringify({ sha256: m.sha256 }),
            });
        } catch (e) {
            console.warn(`gx-renderer: check ${m.address}: ${e}`);
        }
    }

    async function put(m, url, headers) {
        let outcome = "retry";
        try {
            const bytes = await store.bytes(m.seq);
            if (bytes === undefined) {
                await forget(m.seq);
                return;
            }
            const signal = typeof AbortSignal !== "undefined" && AbortSignal.timeout ? AbortSignal.timeout(PUT_TIMEOUT_MS) : undefined;
            const resp = await fetch(url, { method: "PUT", headers, body: bytes, signal });
            if (resp.status >= 200 && resp.status < 300) outcome = "sent";
        } catch {
            outcome = "retry";
        }
        await finish(m.seq, outcome);
    }

    /**
     * Asks for links for `batch` and starts each upload (section 2.5).
     * Resolves once every upload has started, with `uploads`, a promise
     * of their end.
     */
    async function sendBatch(batch) {
        const build = batch[0].buildId;
        counts.linkRequests += 1;
        let results = null;
        let limited = false;
        let retryAfter = null;
        try {
            const sections = batch.map((m) => {
                const s = { address: m.address, layer: m.layer, key: m.key, spanIndex: m.spanIndex, sha256: m.sha256 };
                if (m.inputsSha256) s.inputsSha256 = m.inputsSha256;
                return s;
            });
            const resp = await fetch(`${space()}/build/${build}/upload-links`, {
                method: "POST",
                headers: apiHeaders(),
                body: JSON.stringify({ sections }),
            });
            if (resp.status === 429) {
                limited = true;
                retryAfter = retryAfterMs(resp.headers?.get?.("Retry-After"));
            } else if (resp.status >= 200 && resp.status < 300) {
                const answer = await resp.json();
                if (Array.isArray(answer.results) && answer.results.length === batch.length) {
                    results = answer.results;
                }
            }
        } catch {
            results = null;
        }
        if (limited) {
            // The key is over its link limit: hold the whole lane, and
            // put the batch back without counting a try.
            limitedInARow += 1;
            heldUntil = now() + (retryAfter === null ? backoffMs(limitedInARow) : Math.max(retryAfter, MIN_RETRY_AFTER_MS));
            counts.uploadLinkHolds += 1;
            for (const m of batch) taken.delete(m.seq);
            return { uploads: Promise.resolve() };
        }
        limitedInARow = 0;
        heldUntil = 0;
        if (results === null) {
            for (const m of batch) await finish(m.seq, "retry");
            return { uploads: Promise.resolve() };
        }
        const puts = [];
        for (let i = 0; i < batch.length; i++) {
            const m = batch[i];
            const r = results[i] ?? {};
            if (r.result === "stored") {
                if (r.sha256 !== m.sha256) await report(build, m);
                await finish(m.seq, "stored");
            } else if (r.result === "refused") {
                if ([400, 403, 409].includes(r.status)) await finish(m.seq, "refused", r.status);
                else await finish(m.seq, "retry");
            } else if (r.result === "link" && typeof r.url === "string" && r.headers) {
                await slot();
                if (budget === 0) {
                    release();
                    taken.delete(m.seq);
                    continue;
                }
                puts.push(put(m, r.url, r.headers).finally(release));
            } else {
                await finish(m.seq, "retry");
            }
        }
        return { uploads: Promise.all(puts) };
    }

    /**
     * Sends what is due when no links batch is being asked for. Resolves
     * once the batch's uploads have ended, for the check script; the next
     * batch may start as soon as this one's uploads have all started.
     */
    async function pump() {
        if (!config || budget === 0 || linking || now() < heldUntil) return;
        linking = true;
        let started = null;
        try {
            await pushing;
            await dropOtherBuilds();
            const batch = takeDue();
            if (batch.length > 0) started = await sendBatch(batch);
        } finally {
            linking = false;
        }
        if (started) await started.uploads;
    }

    return {
        counts,
        /** Handles one message from the page. */
        handle(msg) {
            switch (msg.op) {
                case "config":
                    config = { hub: msg.hub, apiKey: msg.apiKey, space: msg.space, buildId: msg.buildId };
                    budget = msg.budget;
                    break;
                case "build":
                    if (config) config.buildId = msg.buildId;
                    break;
                case "budget":
                    budget = msg.budget;
                    break;
                case "section":
                    pushing = pushing.then(() => push(msg)).catch((e) => console.warn(`gx-renderer: ${e}`));
                    return pushing.then(() => pump());
                default:
                    console.warn(`gx-renderer: upload worker: unknown operation ${msg.op}`);
            }
            return pump();
        },
        pump,
        /** A copy of the counters. */
        stats: () => ({ ...counts }),
        /** Entries waiting or being sent, oldest first. */
        entries: () => oldestFirst().map((m) => ({ ...m })),
    };
}

// Started as a Web Worker: open the queue in IndexedDB, take messages
// (those that arrive while it opens wait), and post the counters and try
// what is due once a second.
if (typeof WorkerGlobalScope !== "undefined" && self instanceof WorkerGlobalScope) {
    const waiting = [];
    let uploader = null;
    const warn = (e) => console.warn(`gx-renderer: upload worker: ${e}`);
    self.onmessage = (event) => {
        if (uploader) uploader.handle(event.data).catch(warn);
        else waiting.push(event.data);
    };
    let store;
    try {
        store = await openStore(self.indexedDB);
    } catch (e) {
        console.warn(`gx-renderer: the upload queue stays in memory: ${e}`);
        store = memoryStore();
    }
    const ready = createUploader({
        store,
        fetch: (url, init) => self.fetch(url, init),
        subtle: self.crypto.subtle,
        now: () => Date.now(),
    });
    uploader = await ready;
    for (const msg of waiting.splice(0)) uploader.handle(msg).catch(warn);
    setInterval(() => {
        self.postMessage({ op: "stats", stats: uploader.stats() });
        uploader.pump().catch(warn);
    }, STATS_MS);
}
