use crate::paged_cache::PhysicalBlockId;
use std::collections::HashMap;
use std::sync::atomic::{AtomicU64, Ordering};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum EvictionPolicy {
    Lru,
    Lfu,
}

#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct PrefixCacheStats {
    pub total_nodes: usize,
    pub total_cached_tokens: usize,
    pub total_cached_blocks: usize,
    pub pinned_nodes: usize,
    pub hits: u64,
    pub misses: u64,
    pub evictions: u64,
    pub tenant_count: usize,
}

pub struct RadixNode {
    pub prefix_tokens: Vec<u32>,
    pub blocks: Vec<PhysicalBlockId>,
    pub children: HashMap<u32, RadixNode>,
    pub pinned: bool,
    last_access: AtomicU64,
    access_count: AtomicU64,
}

impl RadixNode {
    pub fn new(prefix_tokens: Vec<u32>, blocks: Vec<PhysicalBlockId>) -> Self {
        Self {
            prefix_tokens,
            blocks,
            children: HashMap::new(),
            pinned: false,
            last_access: AtomicU64::new(0),
            access_count: AtomicU64::new(0),
        }
    }

    fn with_stats(
        prefix_tokens: Vec<u32>,
        blocks: Vec<PhysicalBlockId>,
        last_access: u64,
        access_count: u64,
        pinned: bool,
    ) -> Self {
        Self {
            prefix_tokens,
            blocks,
            children: HashMap::new(),
            pinned,
            last_access: AtomicU64::new(last_access),
            access_count: AtomicU64::new(access_count),
        }
    }

    #[inline]
    fn touch(&self, tick: u64) {
        self.last_access.store(tick, Ordering::Relaxed);
        self.access_count.fetch_add(1, Ordering::Relaxed);
    }

    fn count_subtree(&self) -> (usize, usize, usize, usize) {
        let mut nodes = 0usize;
        let mut tokens = 0usize;
        let mut blocks = 0usize;
        let mut pinned = 0usize;
        for child in self.children.values() {
            nodes += 1;
            tokens += child.prefix_tokens.len();
            blocks += child.blocks.len();
            if child.pinned {
                pinned += 1;
            }
            let (cn, ct, cb, cp) = child.count_subtree();
            nodes += cn;
            tokens += ct;
            blocks += cb;
            pinned += cp;
        }
        (nodes, tokens, blocks, pinned)
    }
}

type EvictionCandidate = ((u64, u64), Option<String>, Vec<u32>);

pub struct RadixCacheTree {
    pub root: RadixNode,
    tenant_roots: HashMap<String, RadixNode>,
    policy: EvictionPolicy,
    clock: AtomicU64,
    hits: AtomicU64,
    misses: AtomicU64,
    evictions: AtomicU64,
}

impl RadixCacheTree {
    pub fn new() -> Self {
        Self::with_policy(EvictionPolicy::Lru)
    }

    pub fn with_policy(policy: EvictionPolicy) -> Self {
        Self {
            root: RadixNode::new(Vec::new(), Vec::new()),
            tenant_roots: HashMap::new(),
            policy,
            clock: AtomicU64::new(1),
            hits: AtomicU64::new(0),
            misses: AtomicU64::new(0),
            evictions: AtomicU64::new(0),
        }
    }

    pub fn policy(&self) -> EvictionPolicy {
        self.policy
    }

    pub fn set_policy(&mut self, policy: EvictionPolicy) {
        self.policy = policy;
    }

    #[inline]
    fn next_tick(&self) -> u64 {
        self.clock.fetch_add(1, Ordering::Relaxed)
    }

    pub fn insert(&mut self, tokens: &[u32], blocks: &[PhysicalBlockId]) {
        let tick = self.next_tick();
        Self::insert_into(&mut self.root, tokens, blocks, tick);
    }

    pub fn insert_for_tenant(&mut self, tenant: &str, tokens: &[u32], blocks: &[PhysicalBlockId]) {
        if tenant.is_empty() {
            self.insert(tokens, blocks);
            return;
        }
        let tick = self.next_tick();
        let root = self
            .tenant_roots
            .entry(tenant.to_string())
            .or_insert_with(|| RadixNode::new(Vec::new(), Vec::new()));
        Self::insert_into(root, tokens, blocks, tick);
    }

    fn insert_into(
        mut curr: &mut RadixNode,
        tokens: &[u32],
        blocks: &[PhysicalBlockId],
        tick: u64,
    ) {
        let mut token_idx = 0;
        let mut block_idx = 0;

        while token_idx < tokens.len() {
            let rem_tokens = &tokens[token_idx..];
            let rem_blocks = &blocks[block_idx.min(blocks.len())..];
            let first_tok = rem_tokens[0];

            if let std::collections::hash_map::Entry::Vacant(entry) = curr.children.entry(first_tok)
            {
                let leaf =
                    RadixNode::with_stats(rem_tokens.to_vec(), rem_blocks.to_vec(), tick, 1, false);
                entry.insert(leaf);
                return;
            }

            let common_len = {
                let child = &curr.children[&first_tok];
                child
                    .prefix_tokens
                    .iter()
                    .zip(rem_tokens)
                    .take_while(|(&a, &b)| a == b)
                    .count()
            };

            let child_len = curr.children[&first_tok].prefix_tokens.len();
            if common_len == child_len {
                let child = curr.children.get_mut(&first_tok).expect("child exists");
                child.touch(tick);
                let consumed_blocks = child.blocks.len().min(rem_blocks.len());
                if rem_tokens.len() == common_len
                    && child.blocks.is_empty()
                    && !rem_blocks.is_empty()
                {
                    child.blocks = rem_blocks.to_vec();
                    return;
                }
                token_idx += common_len;
                block_idx += consumed_blocks;
                curr = child;
            } else {
                // Split existing child node at `common_len`.
                let mut child = curr.children.remove(&first_tok).expect("child exists");
                let old_last = child.last_access.load(Ordering::Relaxed);
                let old_count = child.access_count.load(Ordering::Relaxed);
                let old_pinned = child.pinned;

                let split_blocks = if child.prefix_tokens.is_empty() {
                    0
                } else {
                    (common_len * child.blocks.len()) / child.prefix_tokens.len()
                };

                let mut old_suffix = RadixNode::with_stats(
                    child.prefix_tokens[common_len..].to_vec(),
                    child.blocks[split_blocks..].to_vec(),
                    old_last,
                    old_count,
                    old_pinned,
                );
                old_suffix.children = std::mem::take(&mut child.children);

                let new_split_blocks = if rem_tokens.is_empty() {
                    0
                } else {
                    (common_len * rem_blocks.len()) / rem_tokens.len()
                };

                let mut parent_blocks = child.blocks[..split_blocks].to_vec();
                if parent_blocks.is_empty() && new_split_blocks > 0 {
                    parent_blocks = rem_blocks[..new_split_blocks].to_vec();
                }

                let mut split_node = RadixNode::with_stats(
                    child.prefix_tokens[..common_len].to_vec(),
                    parent_blocks,
                    tick,
                    old_count + 1,
                    old_pinned,
                );
                let suffix_key = old_suffix.prefix_tokens[0];
                split_node.children.insert(suffix_key, old_suffix);

                if common_len < rem_tokens.len() {
                    let leaf_blocks = rem_blocks[new_split_blocks.min(rem_blocks.len())..].to_vec();
                    let new_leaf = RadixNode::with_stats(
                        rem_tokens[common_len..].to_vec(),
                        leaf_blocks,
                        tick,
                        1,
                        false,
                    );
                    let leaf_key = new_leaf.prefix_tokens[0];
                    split_node.children.insert(leaf_key, new_leaf);
                }

                curr.children.insert(first_tok, split_node);
                return;
            }
        }
    }

    pub fn match_prefix(&self, tokens: &[u32]) -> (usize, Vec<PhysicalBlockId>) {
        self.match_in_root(&self.root, tokens)
    }

    pub fn match_prefix_for_tenant(
        &self,
        tenant: &str,
        tokens: &[u32],
    ) -> (usize, Vec<PhysicalBlockId>) {
        if tenant.is_empty() {
            return self.match_prefix(tokens);
        }
        match self.tenant_roots.get(tenant) {
            Some(root) => self.match_in_root(root, tokens),
            None => {
                self.misses.fetch_add(1, Ordering::Relaxed);
                (0, Vec::new())
            }
        }
    }

    fn match_in_root(&self, root: &RadixNode, tokens: &[u32]) -> (usize, Vec<PhysicalBlockId>) {
        let tick = self.next_tick();
        let mut curr = root;
        let mut matched_len = 0;
        let mut matched_blocks = Vec::new();
        let mut token_idx = 0;

        while token_idx < tokens.len() {
            let token = tokens[token_idx];
            if let Some(child) = curr.children.get(&token) {
                let common_len = child
                    .prefix_tokens
                    .iter()
                    .zip(&tokens[token_idx..])
                    .take_while(|(&a, &b)| a == b)
                    .count();

                if common_len == child.prefix_tokens.len() {
                    child.touch(tick);
                    matched_len += common_len;
                    matched_blocks.extend_from_slice(&child.blocks);
                    token_idx += common_len;
                    curr = child;
                } else if common_len > 0 && !child.blocks.is_empty() {
                    let partial_blocks =
                        (common_len * child.blocks.len()) / child.prefix_tokens.len();
                    if partial_blocks > 0 {
                        child.touch(tick);
                        let aligned_tokens =
                            (partial_blocks * child.prefix_tokens.len()) / child.blocks.len();
                        matched_len += aligned_tokens;
                        matched_blocks.extend_from_slice(&child.blocks[..partial_blocks]);
                    }
                    break;
                } else {
                    break;
                }
            } else {
                break;
            }
        }

        if matched_len > 0 {
            self.hits.fetch_add(1, Ordering::Relaxed);
        } else {
            self.misses.fetch_add(1, Ordering::Relaxed);
        }

        (matched_len, matched_blocks)
    }

    pub fn pin(&mut self, tokens: &[u32]) -> bool {
        Self::set_pinned(&mut self.root, tokens, true)
    }

    pub fn pin_for_tenant(&mut self, tenant: &str, tokens: &[u32]) -> bool {
        if tenant.is_empty() {
            return self.pin(tokens);
        }
        match self.tenant_roots.get_mut(tenant) {
            Some(root) => Self::set_pinned(root, tokens, true),
            None => false,
        }
    }

    pub fn unpin(&mut self, tokens: &[u32]) -> bool {
        Self::set_pinned(&mut self.root, tokens, false)
    }

    pub fn unpin_for_tenant(&mut self, tenant: &str, tokens: &[u32]) -> bool {
        if tenant.is_empty() {
            return self.unpin(tokens);
        }
        match self.tenant_roots.get_mut(tenant) {
            Some(root) => Self::set_pinned(root, tokens, false),
            None => false,
        }
    }

    fn set_pinned(mut curr: &mut RadixNode, tokens: &[u32], pinned: bool) -> bool {
        if tokens.is_empty() {
            return false;
        }
        let mut token_idx = 0;
        while token_idx < tokens.len() {
            let first = tokens[token_idx];
            let (common_len, child_len) = {
                let Some(child) = curr.children.get(&first) else {
                    return false;
                };
                let common = child
                    .prefix_tokens
                    .iter()
                    .zip(&tokens[token_idx..])
                    .take_while(|(&a, &b)| a == b)
                    .count();
                (common, child.prefix_tokens.len())
            };

            if common_len != child_len {
                if common_len == tokens.len() - token_idx && common_len > 0 {
                    // Split so only the requested prefix is pinned/unpinned.
                    let mut removed = curr.children.remove(&first).expect("child exists");
                    let old_last = removed.last_access.load(Ordering::Relaxed);
                    let old_count = removed.access_count.load(Ordering::Relaxed);
                    let old_pinned = removed.pinned;
                    let split_blocks =
                        (common_len * removed.blocks.len()) / removed.prefix_tokens.len();

                    let mut suffix = RadixNode::with_stats(
                        removed.prefix_tokens[common_len..].to_vec(),
                        removed.blocks[split_blocks..].to_vec(),
                        old_last,
                        old_count,
                        old_pinned,
                    );
                    suffix.children = std::mem::take(&mut removed.children);

                    let mut prefix_node = RadixNode::with_stats(
                        removed.prefix_tokens[..common_len].to_vec(),
                        removed.blocks[..split_blocks].to_vec(),
                        old_last,
                        old_count,
                        pinned,
                    );
                    prefix_node.children.insert(suffix.prefix_tokens[0], suffix);
                    curr.children.insert(first, prefix_node);
                    return true;
                }
                return false;
            }

            let child = curr.children.get_mut(&first).expect("child exists");
            token_idx += common_len;
            if token_idx == tokens.len() {
                child.pinned = pinned;
                return true;
            }
            curr = child;
        }
        false
    }

    /// Evict unpinned leaf nodes in `Lru` or `Lfu` order until total cached blocks
    /// across all tenants is `<= max_cached_blocks` (or no unpinned leaves remain).
    /// Returns all evicted `PhysicalBlockId`s.
    pub fn evict_until(&mut self, max_cached_blocks: usize) -> Vec<PhysicalBlockId> {
        let mut evicted = Vec::new();
        let mut total_blocks = self.total_cached_blocks();

        while total_blocks > max_cached_blocks {
            let candidate = self.find_eviction_candidate();
            let Some((tenant_opt, path)) = candidate else {
                break;
            };

            let removed_blocks = match tenant_opt {
                None => Self::remove_leaf_at(&mut self.root, &path),
                Some(ref tenant) => self
                    .tenant_roots
                    .get_mut(tenant)
                    .and_then(|root| Self::remove_leaf_at(root, &path)),
            };

            if let Some(blocks) = removed_blocks {
                total_blocks = total_blocks.saturating_sub(blocks.len());
                evicted.extend(blocks);
                self.evictions.fetch_add(1, Ordering::Relaxed);
            } else {
                break;
            }
        }

        evicted
    }

    fn total_cached_blocks(&self) -> usize {
        let (_, _, mut blocks, _) = self.root.count_subtree();
        for root in self.tenant_roots.values() {
            let (_, _, tb, _) = root.count_subtree();
            blocks += tb;
        }
        blocks
    }

    fn find_eviction_candidate(&self) -> Option<(Option<String>, Vec<u32>)> {
        // Score tuple: (primary, secondary) where smaller = evict first.
        let mut best: Option<EvictionCandidate> = None;
        let mut path = Vec::new();

        Self::scan_leaves(&self.root, None, self.policy, &mut path, &mut best);
        for (tenant, root) in &self.tenant_roots {
            Self::scan_leaves(root, Some(tenant), self.policy, &mut path, &mut best);
        }

        best.map(|(_, tenant, path)| (tenant, path))
    }

    fn scan_leaves(
        node: &RadixNode,
        tenant: Option<&str>,
        policy: EvictionPolicy,
        path: &mut Vec<u32>,
        best: &mut Option<EvictionCandidate>,
    ) {
        for (&key, child) in &node.children {
            path.push(key);
            if child.children.is_empty() {
                if !child.pinned {
                    let last = child.last_access.load(Ordering::Relaxed);
                    let freq = child.access_count.load(Ordering::Relaxed);
                    let score = match policy {
                        EvictionPolicy::Lru => (last, freq),
                        EvictionPolicy::Lfu => (freq, last),
                    };
                    let replace = best.as_ref().is_none_or(|(b_score, _, _)| score < *b_score);
                    if replace {
                        *best = Some((score, tenant.map(str::to_string), path.clone()));
                    }
                }
            } else {
                Self::scan_leaves(child, tenant, policy, path, best);
            }
            path.pop();
        }
    }

    fn remove_leaf_at(root: &mut RadixNode, path: &[u32]) -> Option<Vec<PhysicalBlockId>> {
        if path.is_empty() {
            return None;
        }
        let mut curr = root;
        for &key in &path[..path.len() - 1] {
            curr = curr.children.get_mut(&key)?;
        }
        let leaf_key = path[path.len() - 1];
        let leaf = curr.children.remove(&leaf_key)?;
        Some(leaf.blocks)
    }

    pub fn stats(&self) -> PrefixCacheStats {
        let (mut nodes, mut tokens, mut blocks, mut pinned) = self.root.count_subtree();
        for root in self.tenant_roots.values() {
            let (tn, tt, tb, tp) = root.count_subtree();
            nodes += tn;
            tokens += tt;
            blocks += tb;
            pinned += tp;
        }
        PrefixCacheStats {
            total_nodes: nodes,
            total_cached_tokens: tokens,
            total_cached_blocks: blocks,
            pinned_nodes: pinned,
            hits: self.hits.load(Ordering::Relaxed),
            misses: self.misses.load(Ordering::Relaxed),
            evictions: self.evictions.load(Ordering::Relaxed),
            tenant_count: self.tenant_roots.len() + usize::from(!self.root.children.is_empty()),
        }
    }
}

impl Default for RadixCacheTree {
    fn default() -> Self {
        Self::new()
    }
}
