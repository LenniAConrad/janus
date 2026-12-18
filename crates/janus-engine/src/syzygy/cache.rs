//! Least-recently-used cache shared by Syzygy storage.

// Bytes from table files and the helper process are untrusted: parse errors
// are `Err`, never a panic. Tests keep their unwraps.
#![cfg_attr(not(test), deny(clippy::unwrap_used, clippy::expect_used))]

use std::collections::HashMap;
use std::hash::Hash;

/// Used for the sentinel index marking the absence of a neighbor in the LRU list.
const NO_SLOT: usize = usize::MAX;

/// One cache slot, linked into the recency list while it contains a value.
struct Slot<K, V> {
    key: K,
    value: Option<V>,
    bytes: usize,
    prev: usize,
    next: usize,
}

/// Byte-budgeted LRU shared by parsed tables and cached file ranges.
///
/// Point lookups and recency updates are constant time. The recency list
/// alone determines eviction order. Callers may keep a lease on an evicted
/// value while finishing a probe.
pub(super) struct LruCache<K, V> {
    budget: usize,
    used: usize,
    map: HashMap<K, usize>,
    slots: Vec<Slot<K, V>>,
    free: Vec<usize>,
    head: usize,
    tail: usize,
}

impl<K: Copy + Eq + Hash, V> LruCache<K, V> {
    pub(super) fn new(budget: usize) -> Self {
        Self {
            budget,
            used: 0,
            map: HashMap::new(),
            slots: Vec::new(),
            free: Vec::new(),
            head: NO_SLOT,
            tail: NO_SLOT,
        }
    }

    pub(super) fn budget(&self) -> usize {
        self.budget
    }

    #[cfg(test)]
    pub(super) fn used_bytes(&self) -> usize {
        self.used
    }

    #[cfg(test)]
    pub(super) fn recency_order(&self) -> Vec<K> {
        let mut keys = Vec::new();
        let mut cursor = self.head;
        while cursor != NO_SLOT {
            let slot = &self.slots[cursor];
            keys.push(slot.key);
            cursor = slot.next;
        }
        keys
    }

    /// Shrinks or grows the budget immediately. Keep the most recent values
    /// that fit, then release slab capacity when the cache is disabled.
    pub(super) fn resize(&mut self, budget: usize) {
        if budget == 0 {
            *self = Self::new(0);
            return;
        }
        self.budget = budget;
        while self.used > budget {
            self.evict_tail();
        }
        if self.slots.len() > self.map.len().saturating_mul(2) {
            let mut compact = Self::new(budget);
            let mut index = self.tail;
            while index != NO_SLOT {
                let slot = &mut self.slots[index];
                if let Some(value) = slot.value.take() {
                    compact.insert(slot.key, value, slot.bytes);
                }
                index = slot.prev;
            }
            *self = compact;
        }
    }

    pub(super) fn get(&mut self, key: K) -> Option<&V> {
        let &index = self.map.get(&key)?;
        self.unlink(index);
        self.push_front(index);
        self.slots[index].value.as_ref()
    }

    /// Inserts a value with its allocation charge. Values too large to fit
    /// remain usable by the caller and leave the resident cache alone.
    pub(super) fn insert(&mut self, key: K, value: V, bytes: usize) {
        if bytes > self.budget || self.get(key).is_some() {
            return;
        }
        while self.used > self.budget - bytes {
            self.evict_tail();
        }

        let slot = Slot {
            key,
            value: Some(value),
            bytes,
            prev: NO_SLOT,
            next: NO_SLOT,
        };
        let index = if let Some(recycled) = self.free.pop() {
            self.slots[recycled] = slot;
            recycled
        } else {
            self.slots.push(slot);
            self.slots.len() - 1
        };
        self.used += bytes;
        self.map.insert(key, index);
        self.push_front(index);
    }

    /// Used for detaching a slot from the LRU list without freeing it.
    ///
    /// # Arguments
    ///
    /// * `index` - slot index currently linked into the list
    fn unlink(&mut self, index: usize) {
        let (prev, next) = {
            let slot = &self.slots[index];
            (slot.prev, slot.next)
        };
        if prev == NO_SLOT {
            self.head = next;
        } else {
            self.slots[prev].next = next;
        }
        if next == NO_SLOT {
            self.tail = prev;
        } else {
            self.slots[next].prev = prev;
        }
    }

    /// Used for linking a detached slot in as the most recently used.
    ///
    /// # Arguments
    ///
    /// * `index` - slot index not currently linked into the list
    fn push_front(&mut self, index: usize) {
        let old_head = self.head;
        {
            let slot = &mut self.slots[index];
            slot.prev = NO_SLOT;
            slot.next = old_head;
        }
        if old_head != NO_SLOT {
            self.slots[old_head].prev = index;
        }
        self.head = index;
        if self.tail == NO_SLOT {
            self.tail = index;
        }
    }

    /// Used for evicting the least recently used value.
    ///
    /// The freed slot index is recycled and the byte accounting shrinks by
    /// the evicted value's charge.
    fn evict_tail(&mut self) {
        let index = self.tail;
        if index == NO_SLOT {
            return;
        }
        self.unlink(index);
        let slot = &mut self.slots[index];
        slot.value = None;
        self.map.remove(&slot.key);
        self.used -= slot.bytes;
        self.free.push(index);
    }
}
