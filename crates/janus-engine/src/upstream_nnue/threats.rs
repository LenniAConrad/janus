//! Lazy `FullThreats` slots, the refresh cache and materialization.
//!
//! Each perspective can start from an accurate ancestor or a fresh set of
//! contacts. The move chain also drives the `HalfKA` accumulator in `half_ka`.

use super::accumulation::{add_i8_features, apply_feature_delta, apply_i8_feature_pair};
use super::contacts::{
    active_threat_instances_into, project_threat_instances, ActiveThreatInstances, Placement,
    ThreatInstance,
};
use super::{
    file, search_state::PlyLink, threat_delta::StepDelta, StockfishBoard, UpstreamNnue,
    UpstreamNnueSearchState, BLACK, LAYER_STACKS, THREAT_DIMENSIONS, TRANSFORMED_DIMENSIONS, WHITE,
};

/// Used for capping the physical parent links followed while looking for a threat seed.
///
/// Null plies alias slots and add no link, so this is not a logical ply bound.
/// A seed must be accurate and share the observing king's file half, and
/// every slot between it and the child must carry a step (see
/// [`chain_ancestor`]). A seed further away is not used: the perspective is
/// rebuilt through its cache entry instead.
///
/// The limit is a cost choice, not a correctness one; every limit gives the
/// same sums. Replaying costs about one step's contact scan per link, while a
/// cached rebuild costs one enumeration and one merge whatever the distance.
pub(super) const MAX_THREAT_ANCESTOR_GAP: usize = 3;

/// Used for sizing the contact-position batches of
/// [`UpstreamNnue::apply_threat_instance_diff`].
///
/// A child's difference from its parent is usually a few dozen contacts, so
/// one batch a sign covers it, and the two 128-byte arrays cost nothing to
/// initialize per call; a longer difference is applied batch by batch.
pub(super) const MERGE_BATCH: usize = 64;

/// Lazily materialized `FullThreats` state for one physical search ply.
///
/// A real move overwrites the child slot's parent link and step and clears
/// `accurate` before any evaluation can reuse its sums. The sums and
/// orientations may still hold a previous sibling's data until
/// materialization completes. Null children alias an existing physical slot
/// instead of invalidating it.
pub(super) struct ThreatSlot {
    /// Used for holding the active threat-row sums for White and Black king perspectives.
    pub(super) accumulation: [[i16; TRANSFORMED_DIMENSIONS]; 2],
    /// Used for holding the material-bucket threat PSQT sums for both perspectives.
    pub(super) psqt: [[i64; LAYER_STACKS]; 2],
    /// Used for recording the file-half orientation of each perspective's king
    /// when sums were built.
    pub(super) orientations: [u8; 2],
    /// Used for tracking whether sums and orientations describe the current placement.
    ///
    /// This is maintained by lifecycle calls, not verified by a position key.
    pub(super) accurate: bool,
}

impl ThreatSlot {
    /// Used for allocating an inaccurate zeroed slot.
    pub(super) const fn new() -> Self {
        Self {
            accumulation: [[0; TRANSFORMED_DIMENSIONS]; 2],
            psqt: [[0; LAYER_STACKS]; 2],
            orientations: [0; 2],
            accurate: false,
        }
    }
}

/// The last rebuilt sums of one threat perspective in one king orientation.
///
/// A perspective with no seedable ancestor (its king crossed a file half, or
/// every ancestor within [`MAX_THREAT_ANCESTOR_GAP`] is inaccurate) would
/// otherwise add every contact row again. The entry holds the sums and the
/// contacts of the last such position for its `(perspective, orientation)`,
/// so the next one can apply the contact difference instead, as a parent
/// seed does. The feature index depends on the king only through its
/// orientation, so the entry's rows mean the same in every position that
/// shares it, and the sums are the same wrapping total either way.
pub(super) struct ThreatRefreshEntry {
    /// Used for the perspective's transform sums at the recorded contacts.
    pub(super) accumulation: [i16; TRANSFORMED_DIMENSIONS],
    /// Used for holding the exact material-bucket PSQT sums for the recorded contacts.
    pub(super) psqt: [i64; LAYER_STACKS],
    /// Used for the canonical contacts the sums were built from.
    pub(super) instances: ActiveThreatInstances,
    /// Used for tracking whether the entry has recorded any position in this search.
    pub(super) valid: bool,
}

impl ThreatRefreshEntry {
    /// Used for allocating an empty entry that no rebuild may seed from.
    pub(super) const fn new() -> Self {
        Self {
            accumulation: [0; TRANSFORMED_DIMENSIONS],
            psqt: [0; LAYER_STACKS],
            instances: ActiveThreatInstances::new(),
            valid: false,
        }
    }
}

/// Used for selecting the slot one perspective's threat sums should be seeded from.
///
/// The search path is walked upwards from the slot being materialized. A
/// candidate is usable only when its sums are accurate and its king shares
/// `orientation`, because the `FullThreats` feature index depends on the
/// seeding position's king solely through `threat_orientation`; every other
/// property of that position is accounted for by replaying the chain's steps.
/// The first usable candidate ends the walk. A slot without a step (the root,
/// or a castle) ends it unsuccessfully, because the board before it cannot be
/// replayed.
///
/// # Arguments
///
/// * `slots` - per-ply threat slots of the current search path
/// * `links` - moves and physical parents on the same path
/// * `slot_index` - slot being materialized
/// * `perspective` - Stockfish color selector of the observing king
/// * `orientation` - file half of the observing king in the new position
///
/// # Returns
///
/// The slot to seed from and the number of steps to replay, or `None` when
/// the perspective must be rebuilt. Null plies alias slots and add no step.
fn chain_ancestor(
    slots: &[ThreatSlot],
    links: &[Option<PlyLink>],
    slot_index: usize,
    perspective: usize,
    orientation: u8,
) -> Option<(usize, usize)> {
    let mut current = slot_index;
    for gap in 1..=MAX_THREAT_ANCESTOR_GAP {
        let index = links[current]?.parent;
        if index >= current {
            return None;
        }
        let ancestor = &slots[index];
        if ancestor.accurate && ancestor.orientations[perspective] == orientation {
            return Some((index, gap));
        }
        current = index;
    }
    None
}

/// Used for counting the contacts that differ between two canonical sorted collections.
///
/// This is the number of rows [`UpstreamNnue::apply_threat_instance_diff`]
/// would consider, before the model-validity filter that both it and a full
/// rebuild apply. Comparing it against the unfiltered rebuild width is
/// therefore the consistent comparison, and it needs no index projection.
///
/// # Arguments
///
/// * `left` - contacts of the candidate seed position, ascending
/// * `right` - contacts of the position being materialized, ascending
///
/// # Returns
///
/// The size of the symmetric difference of the two collections.
fn contact_difference_len(left: &[ThreatInstance], right: &[ThreatInstance]) -> usize {
    let mut difference = 0;
    let mut left_index = 0;
    let mut right_index = 0;
    // Cursors and count advance by comparison results, not branches, as in
    // `UpstreamNnue::apply_threat_instance_diff`.
    while left_index < left.len() && right_index < right.len() {
        let a = left[left_index];
        let b = right[right_index];
        difference += usize::from(a != b);
        left_index += usize::from(a <= b);
        right_index += usize::from(b <= a);
    }
    difference + (left.len() - left_index) + (right.len() - right_index)
}

/// Used for returning the only king-square property used by `FullThreats` feature indices.
pub(super) const fn threat_orientation(king_square: usize) -> u8 {
    if file(king_square) < 4 {
        0
    } else {
        1
    }
}
impl UpstreamNnue {
    /// Used for materializing one inaccurate threat slot from an ancestor seed or a refresh.
    ///
    /// Contact work happens only at a real incremental evaluation. Each
    /// perspective is seeded independently from the nearest accurate ancestor
    /// slot whose king shares this position's file half: that slot's sums are
    /// copied, and the steps between the two are replayed backward from this
    /// position's board, each step's contact difference applied with its
    /// forward sign. Both perspectives share one replay, so a step is measured
    /// once however many perspectives need it. A perspective with no such
    /// ancestor within [`MAX_THREAT_ANCESTOR_GAP`] steps, or whose chain meets
    /// a slot without a step, is rebuilt from this position's canonical
    /// contact set through its rebuild cache entry; only then are this
    /// position's contacts enumerated. The completed slot is exact and
    /// reusable by later calls.
    ///
    /// # Arguments
    ///
    /// * `state` - worker-local incremental state
    /// * `board` - Stockfish-coded piece placement of the new position
    /// * `occupied` - Stockfish-indexed occupancy mask of `board`, supplied by
    ///   the caller because a [`Position`](janus_core::Position) already holds
    ///   it
    /// * `king_squares` - Stockfish king square per perspective, supplied by
    ///   the caller because a [`Position`](janus_core::Position) already knows
    ///   both and scanning the board for them costs two sweeps per evaluation
    /// * `slot_index` - slot to materialize
    ///
    /// # Panics
    ///
    /// Panics only when the slot links break the invariant the ancestor walk
    /// just checked, or when a step's contact difference exceeds its
    /// board-derived bound.
    pub(super) fn materialize_threat_slot(
        &self,
        state: &mut UpstreamNnueSearchState,
        board: &StockfishBoard,
        occupied: u64,
        king_squares: [usize; 2],
        slot_index: usize,
    ) {
        if state.threat_slots[slot_index].accurate {
            return;
        }

        let UpstreamNnueSearchState {
            threat_slots,
            links,
            contacts,
            threat_refresh,
            step_delta,
            ..
        } = state;
        let orientations = king_squares.map(threat_orientation);
        let sources = [WHITE, BLACK].map(|perspective| {
            chain_ancestor(
                threat_slots,
                links,
                slot_index,
                perspective,
                orientations[perspective],
            )
        });

        let (ancestors, children) = threat_slots.split_at_mut(slot_index);
        let child = &mut children[0];
        let mut seed_gaps = [0_usize; 2];
        for perspective in [WHITE, BLACK] {
            if let Some((index, gap)) = sources[perspective] {
                let source = &ancestors[index];
                child.accumulation[perspective].copy_from_slice(&source.accumulation[perspective]);
                child.psqt[perspective] = source.psqt[perspective];
                seed_gaps[perspective] = gap;
            }
        }

        if seed_gaps.iter().any(|&gap| gap > 0) {
            let changed_rows = self.replay_seed_chain(
                &links[..=slot_index],
                child,
                Placement::new(board, occupied),
                king_squares,
                seed_gaps,
                step_delta,
            );
            #[cfg(test)]
            state.counters.record_threat_replay(changed_rows);
            #[cfg(not(test))]
            let _ = changed_rows;
        }

        if sources.iter().any(Option::is_none) {
            active_threat_instances_into(Placement::new(board, occupied), contacts);
            for perspective in [WHITE, BLACK] {
                if sources[perspective].is_none() {
                    let (rows, cached) = self.rebuild_threat_perspective(
                        &mut threat_refresh
                            [2 * perspective + usize::from(orientations[perspective])],
                        &mut child.accumulation[perspective],
                        &mut child.psqt[perspective],
                        contacts,
                        perspective,
                        king_squares[perspective],
                    );
                    #[cfg(test)]
                    state.counters.record_threat_refresh(rows, cached);
                    #[cfg(not(test))]
                    let _ = (rows, cached);
                }
            }
        }
        child.orientations = orientations;
        child.accurate = true;

        #[cfg(test)]
        state.counters.record_threat_sources(seed_gaps);
    }

    /// Used for replaying a seed chain backward from the child's board and
    /// applying, to each seeded perspective, the net contact difference
    /// between the child and that perspective's seed.
    ///
    /// The child's sums must already hold each seeded perspective's ancestor
    /// sums. The steps' differences accumulate as the replay walks back; when
    /// it reaches a perspective's seed, the accumulated lists are sorted and
    /// merged, so contacts the chain created and destroyed again cost no row.
    ///
    /// # Arguments
    ///
    /// * `links` - move records up to and including the child
    /// * `child` - the slot being materialized
    /// * `placement` - the child's board and occupancy
    /// * `king_squares` - Stockfish king square per perspective
    /// * `seed_gaps` - steps to each perspective's seed, `0` when it has none
    /// * `step_delta` - reusable difference buffer
    ///
    /// # Returns
    ///
    /// The number of model-valid rows applied.
    ///
    /// # Panics
    ///
    /// Panics when the chain lacks a step or link that [`chain_ancestor`]
    /// found.
    fn replay_seed_chain(
        &self,
        links: &[Option<PlyLink>],
        child: &mut ThreatSlot,
        placement: Placement<'_>,
        king_squares: [usize; 2],
        seed_gaps: [usize; 2],
        step_delta: &mut StepDelta,
    ) -> usize {
        let replay = seed_gaps[WHITE].max(seed_gaps[BLACK]);
        let mut scratch = *placement.board;
        let mut scratch_occupied = placement.occupied;
        let mut index = links.len() - 1;
        let mut changed_rows = 0;
        step_delta.clear();
        for depth in 1..=replay {
            // Invariant: `chain_ancestor` found a step at every depth to its gap.
            #[allow(clippy::expect_used)]
            let link = links[index].expect("a seed chain has a step at every replayed depth");
            index = link.parent;
            link.step
                .replay_backward(&mut scratch, &mut scratch_occupied, step_delta);
            for perspective in [WHITE, BLACK] {
                if depth == seed_gaps[perspective] {
                    step_delta.sort();
                    changed_rows += self.apply_threat_instance_diff(
                        &mut child.accumulation[perspective],
                        &mut child.psqt[perspective],
                        step_delta.removed(),
                        step_delta.added(),
                        perspective,
                        king_squares[perspective],
                    );
                }
            }
        }
        changed_rows
    }

    /// Used for rebuilding one perspective that no ancestor can seed, then
    /// recording the result in its rebuild cache entry.
    ///
    /// The entry's sums seed the rebuild when its contacts differ from this
    /// position's by fewer rows than a full rebuild would add; otherwise the
    /// perspective is rebuilt from nothing. Either way the entry then holds
    /// this position, so the next rebuild in the same orientation starts
    /// from it.
    ///
    /// # Arguments
    ///
    /// * `entry` - the rebuild cache entry for this perspective and its king
    ///   orientation
    /// * `accumulation` - the perspective's transform sums, overwritten
    /// * `psqt` - the perspective's PSQT sums, overwritten
    /// * `instances` - this position's canonical contacts
    /// * `perspective` - perspective being rebuilt
    /// * `king_square` - that perspective's Stockfish king square
    ///
    /// # Returns
    ///
    /// The rows applied, and whether the entry seeded the rebuild.
    fn rebuild_threat_perspective(
        &self,
        entry: &mut ThreatRefreshEntry,
        accumulation: &mut [i16; TRANSFORMED_DIMENSIONS],
        psqt: &mut [i64; LAYER_STACKS],
        instances: &ActiveThreatInstances,
        perspective: usize,
        king_square: usize,
    ) -> (usize, bool) {
        let cached = entry.valid
            && contact_difference_len(entry.instances.as_slice(), instances.as_slice())
                < instances.as_slice().len();
        let rows = if cached {
            accumulation.copy_from_slice(&entry.accumulation);
            *psqt = entry.psqt;
            self.apply_threat_instance_diff(
                accumulation,
                psqt,
                entry.instances.as_slice(),
                instances.as_slice(),
                perspective,
                king_square,
            )
        } else {
            self.refresh_threat_perspective(
                accumulation,
                psqt,
                instances.as_slice(),
                perspective,
                king_square,
            )
        };
        entry.accumulation.copy_from_slice(accumulation);
        entry.psqt = *psqt;
        entry.instances.copy_prefix_from(instances);
        entry.valid = true;
        (rows, cached)
    }

    /// Used for rebuilding one perspective from a canonical occupied-contact collection.
    ///
    /// # Returns
    ///
    /// The number of model-valid rows accumulated, which is every valid
    /// contact of the perspective. Callers compare it against the changed-row
    /// count of a parent-seeded delta to see how threat row work divides.
    fn refresh_threat_perspective(
        &self,
        accumulation: &mut [i16; TRANSFORMED_DIMENSIONS],
        psqt: &mut [i64; LAYER_STACKS],
        instances: &[ThreatInstance],
        perspective: usize,
        king_square: usize,
    ) -> usize {
        accumulation.fill(0);
        psqt.fill(0);
        let features =
            project_threat_instances(instances, perspective, king_square, &self.threat_tables);
        add_i8_features(
            accumulation,
            psqt,
            features.as_slice(),
            &self.transformer.threat_weights,
            &self.transformer.threat_psqt_weights,
        );
        features.as_slice().len()
    }

    /// Used for applying the sorted multiset difference between two contact collections.
    ///
    /// Rows of contacts only `source` holds are subtracted and rows of
    /// contacts only `child` holds are added; equal contacts cancel one for
    /// one. `source` is a rebuild cache entry's contacts and `child` the
    /// position's, or `source` the contacts a seed chain destroyed and
    /// `child` those it created. Feature indices are valid for both because
    /// callers require the seed's king to share the child's file half, which
    /// is the only king property the `FullThreats` index depends on.
    ///
    /// One merge pass walks both sorted collections and records the positions
    /// of contacts only `source` has and contacts only `child` has. The pass
    /// advances its two cursors and its two output counts by comparison
    /// results rather than by branches, so its cost does not depend on how
    /// the collections interleave. Positions are collected in batches of
    /// [`MERGE_BATCH`]; each batch's model-valid rows are then applied,
    /// same-sign rows two at a time so each pair costs one pass over the
    /// 1,024-lane destination. Row order differs from a removed-then-added
    /// walk, but every row is one wrapping addition or subtraction, so the
    /// sums are identical.
    ///
    /// # Returns
    ///
    /// The number of model-valid changed rows applied.
    pub(super) fn apply_threat_instance_diff(
        &self,
        accumulation: &mut [i16; TRANSFORMED_DIMENSIONS],
        psqt: &mut [i64; LAYER_STACKS],
        source: &[ThreatInstance],
        child: &[ThreatInstance],
        perspective: usize,
        king_square: usize,
    ) -> usize {
        let mut removed = [0_u16; MERGE_BATCH];
        let mut added = [0_u16; MERGE_BATCH];
        let mut removed_count = 0;
        let mut added_count = 0;
        let mut changed_rows = 0;
        let mut source_index = 0;
        let mut child_index = 0;
        while source_index < source.len() && child_index < child.len() {
            let left = source[source_index];
            let right = child[child_index];
            let only_source = left < right;
            let only_child = right < left;
            // Contact positions are below MAX_ACTIVE_THREATS, far inside u16.
            removed[removed_count] = source_index as u16;
            removed_count += usize::from(only_source);
            added[added_count] = child_index as u16;
            added_count += usize::from(only_child);
            source_index += usize::from(!only_child);
            child_index += usize::from(!only_source);
            if removed_count == MERGE_BATCH || added_count == MERGE_BATCH {
                changed_rows += self.apply_contact_rows(
                    accumulation,
                    psqt,
                    removed[..removed_count]
                        .iter()
                        .map(|&position| source[usize::from(position)]),
                    -1,
                    perspective,
                    king_square,
                );
                changed_rows += self.apply_contact_rows(
                    accumulation,
                    psqt,
                    added[..added_count]
                        .iter()
                        .map(|&position| child[usize::from(position)]),
                    1,
                    perspective,
                    king_square,
                );
                removed_count = 0;
                added_count = 0;
            }
        }
        for index in source_index..source.len() {
            if removed_count == MERGE_BATCH {
                changed_rows += self.apply_contact_rows(
                    accumulation,
                    psqt,
                    removed
                        .iter()
                        .map(|&position| source[usize::from(position)]),
                    -1,
                    perspective,
                    king_square,
                );
                removed_count = 0;
            }
            removed[removed_count] = index as u16;
            removed_count += 1;
        }
        for index in child_index..child.len() {
            if added_count == MERGE_BATCH {
                changed_rows += self.apply_contact_rows(
                    accumulation,
                    psqt,
                    added.iter().map(|&position| child[usize::from(position)]),
                    1,
                    perspective,
                    king_square,
                );
                added_count = 0;
            }
            added[added_count] = index as u16;
            added_count += 1;
        }
        changed_rows += self.apply_contact_rows(
            accumulation,
            psqt,
            removed[..removed_count]
                .iter()
                .map(|&position| source[usize::from(position)]),
            -1,
            perspective,
            king_square,
        );
        changed_rows += self.apply_contact_rows(
            accumulation,
            psqt,
            added[..added_count]
                .iter()
                .map(|&position| child[usize::from(position)]),
            1,
            perspective,
            king_square,
        );
        changed_rows
    }

    /// Used for applying the model-valid rows of a sequence of contacts with one sign.
    ///
    /// # Arguments
    ///
    /// * `accumulation` - 1,024-lane transform sums to update
    /// * `psqt` - material-bucket PSQT sums to update
    /// * `contacts` - the contacts whose rows to apply
    /// * `sign` - exactly `-1` for removed rows or `1` for added rows
    /// * `perspective` - king perspective of the sums
    /// * `king_square` - that perspective's king square
    ///
    /// # Returns
    ///
    /// The number of model-valid rows applied.
    fn apply_contact_rows(
        &self,
        accumulation: &mut [i16; TRANSFORMED_DIMENSIONS],
        psqt: &mut [i64; LAYER_STACKS],
        contacts: impl Iterator<Item = ThreatInstance>,
        sign: i32,
        perspective: usize,
        king_square: usize,
    ) -> usize {
        let mut applied = 0;
        let mut pending: Option<usize> = None;
        for contact in contacts {
            let feature = contact.feature(perspective, king_square, &self.threat_tables);
            if feature < THREAT_DIMENSIONS {
                applied += 1;
                if let Some(first) = pending.take() {
                    apply_i8_feature_pair(
                        accumulation,
                        psqt,
                        first,
                        feature,
                        sign,
                        &self.transformer.threat_weights,
                        &self.transformer.threat_psqt_weights,
                    );
                } else {
                    pending = Some(feature);
                }
            }
        }
        if let Some(feature) = pending {
            apply_feature_delta(
                accumulation,
                psqt,
                feature,
                sign,
                &self.transformer.threat_weights,
                &self.transformer.threat_psqt_weights,
            );
        }
        applied
    }
}
