"""CompositeLinker: one UnifiedCacheLinker that fronts several (kvcr DRAM + atrium HBM pool).

v1 rules: each request is served by ONE child (the longer restorable prefix; first child wins ties, so list kvcr
first); a batch may mix children, so the layer counter waits on every child that has loads in the batch.
Offload goes to the first child only (kvcr write-through; atrium publishes through its own hooks).
A child that raises in lookup counts as a miss.
"""
import logging
import os
from typing import Optional

from sglang.srt.mem_cache.unified_cache.unified_cache_linker import UnifiedCacheLinker

logger = logging.getLogger(__name__)


class _MergedCounter:
    """layer_done_counter for a batch: set_consumer(n) fans out; wait_until(l) waits on each active child."""

    def __init__(self, owner):
        self._o = owner
        self._active = []  # [(child, child_index)] for the consumer batch

    def set_consumer(self, index):
        self._active = self._o._batches.get(index, [])
        for child, idx in self._active:
            child.layer_done_counter.set_consumer(idx)

    def wait_until(self, threshold):
        for child, _ in self._active:
            child.layer_done_counter.wait_until(threshold)


class CompositeLinker(UnifiedCacheLinker):
    def __init__(self, children):
        assert children, "need at least one child linker"
        self.children = list(children)
        self.primary = self.children[0]
        self.pools = self.primary.pools
        self.forward_stream = getattr(self.primary, "forward_stream", None)
        self.load_mode = self.primary.load_mode
        self.prefetch_policy = self.primary.prefetch_policy
        self.local_storage_medium = self.primary.local_storage_medium
        self.local_storage_ownership = self.primary.local_storage_ownership
        self.publishes_kv_events = self.primary.publishes_kv_events
        self.requires_lookup_confirmation = any(c.requires_lookup_confirmation for c in self.children)
        self.layer_done_counter = _MergedCounter(self)
        self._winner = {}
        self.wins = {}  # child class name -> requests whose lookup it won (per-tier hit evidence)
        self._queued = []  # children with a queued load since the last start
        self._batches = {}  # composite index -> [(child, child index)]
        self._next = 0
        self.child_errors = {}
        self.offload_enabled = os.environ.get("COMPOSITE_PRIMARY_OFFLOAD", "1") == "1"  # 0: lookup-only primary (ablation)
        logger.info("CompositeLinker up: children=%s", [type(c).__name__ for c in self.children])

    def stats(self):
        return {**{f"wins.{k}": v for k, v in self.wins.items()}, **{f"errors.{k}": v for k, v in self.child_errors.items()}}

    def add_child(self, child):
        """A late child (atrium's rank is built after the cache). Its counter is reached through the merged one."""
        self.children.append(child)
        logger.info("CompositeLinker: late child joined: %s", type(child).__name__)
        self.requires_lookup_confirmation |= child.requires_lookup_confirmation

    def remove_child(self, child):
        self.children.remove(child)
        for w in [r for r, c in self._winner.items() if c is child]:
            del self._winner[w]

    # --- lookup / load -------------------------------------------------------
    def lookup(self, rid, transfers):
        best, best_top, best_lens = None, 0, []
        for c in self.children:
            try:
                lens = c.lookup(rid, transfers)
            except Exception:
                logger.exception("child %s lookup failed", type(c).__name__)
                self.child_errors[type(c).__name__] = self.child_errors.get(type(c).__name__, 0) + 1
                continue
            top = max(lens, default=0)
            if top > best_top:  # strict: ties keep the earlier child
                best, best_top, best_lens = c, top, lens
        if best is not None:
            self._winner[rid] = best
            n = type(best).__name__
            self.wins[n] = self.wins.get(n, 0) + 1
            if self.wins[n] == 1 or self.wins[n] % 100 == 0:
                logger.info("CompositeLinker stats: %s", self.stats())
        return best_lens

    def confirm_lookup(self, rid, transfers, hit_pages):
        w = self._winner.get(rid)
        ok = w.confirm_lookup(rid, transfers, hit_pages) if w else True
        if not hit_pages or not ok:
            self._winner.pop(rid, None)
        return ok

    def load(self, rid, transfers):
        w = self._winner[rid]
        ok = w.load(rid, transfers)
        if ok and w not in self._queued:
            self._queued.append(w)
        return ok

    def start_layer_wise_loading(self):
        n, self._next = self._next, self._next + 1
        self._batches[n] = [(c, c.start_layer_wise_loading()) for c in self._queued]
        self._queued = []
        return n

    def finish_layer_wise_loading(self, counter_index):
        results = [c.finish_layer_wise_loading(i) for c, i in self._batches.pop(counter_index, [])]  # no short-circuit
        return all(results)

    def cancel_queued_load(self, rid):
        w = self._winner.get(rid)
        return w.cancel_queued_load(rid) if w else False

    # --- offload (first child only) ------------------------------------------
    def offload(self, transfers, session_id: Optional[str] = None):
        if not self.offload_enabled:
            return False
        return self.primary.offload(transfers, session_id)

    def num_completed_offloads(self):
        return self.primary.num_completed_offloads()

    def pop_completed_offload(self):
        return self.primary.pop_completed_offload()

    # --- fan-out helpers -------------------------------------------------------
    def set_request_context(self, handle, kv_hints):
        for c in self.children:
            c.set_request_context(handle, kv_hints)

    def release_request_context(self, handle):
        for c in self.children:
            c.release_request_context(handle)
        self._winner.pop(getattr(handle, "rid", None), None)

    def pop_storage_removals(self):
        return [h for c in self.children for h in c.pop_storage_removals()]

    def get_kv_hint_sources(self):
        return [s for c in self.children for s in c.get_kv_hint_sources()]

    def prefetch(self, transfers):
        return self.primary.prefetch(transfers)

    def reset(self):
        for c in self.children:
            c.reset()
        self._winner.clear(); self._queued = []; self._batches.clear()

    def close(self):
        for c in self.children:
            c.close()


class AtriumKvcrLinker(CompositeLinker):
    """Chosen by linker_factory for `--unified-cache-external-linker-backend kvcr` when the config has an "atrium" key
    (the backend NAME stays kvcr: Dynamo's kvcr hint topology check requires it). Builds the kvcr child from the config
    minus the "atrium" key; atrium (ATRIUM_SGL_COMPOSITE=1) joins later through add_child()."""

    def __init__(self, server_args, params, *, components, extra_config, forward_stream=None):
        from sglang.srt.mem_cache.storage.kvcr.kvcr_direct_linker import KVCRDirectLinker

        extra_config = {k: v for k, v in extra_config.items() if k != "atrium"}
        kvcr = KVCRDirectLinker(server_args, params, components=components, extra_config=extra_config,
                                forward_stream=forward_stream)
        super().__init__([kvcr])
