use air_core::arch::{DecayKind, Mixer};
use air_ice::kivi_compression::KiviCompressor;
use air_ice::paged_cache::{PagedKvCache, PhysicalBlockId};
use air_ice::radix_tree::{EvictionPolicy, RadixCacheTree};
use air_ice::sinks::AttentionSinkManager;
use air_ice::spill_dma::{GovernorState, GovernorThresholds, NvmeSpillManager, ResourceGovernor};

#[test]
fn test_paged_cache_allocation() {
    let mut cache = PagedKvCache::new(10);
    let block = cache.allocate_block(1).unwrap();
    assert_eq!(cache.ref_count(block), 1);
    assert_eq!(cache.get_block_table(1).unwrap().len(), 1);
    cache.free_sequence(1);
    assert_eq!(cache.ref_count(block), 0);
    assert_eq!(cache.free_block_count(), 10);
}

#[test]
fn test_hybrid_qwen3_next_vram_savings_75_percent() {
    // 48-layer Qwen3-Next 3:1 hybrid: 36 GatedDeltaNet + 12 Sdpa attention layers
    let layers: Vec<Mixer> = (0..48)
        .map(|l| {
            if l % 4 == 3 {
                Mixer::Sdpa
            } else {
                Mixer::GatedDeltaNet {
                    d_state: 128,
                    channel_gate: false,
                }
            }
        })
        .collect();

    let mut cache = PagedKvCache::with_layers(64, layers);
    let mut allocated_attn = 0usize;
    let mut allocated_gdn = 0usize;

    for l in 0..48 {
        match cache.allocate_layer_block(42, l).unwrap() {
            Some(_) => allocated_attn += 1,
            None => allocated_gdn += 1,
        }
    }

    assert_eq!(allocated_gdn, 36);
    assert_eq!(allocated_attn, 12);
    // 12 blocks used instead of 48 => exact 75% VRAM block saving
    assert_eq!(cache.used_block_count(), 12);
    assert_eq!(cache.free_block_count(), 52);

    for l in 0..48 {
        if l % 4 == 3 {
            assert_eq!(cache.blocks_for_layer(42, l).unwrap().len(), 1);
        } else {
            assert!(cache.blocks_for_layer(42, l).is_none());
        }
    }

    cache.free_sequence(42);
    assert_eq!(cache.used_block_count(), 0);
}

#[test]
fn test_hybrid_mamba2_and_lightning_skip_kv() {
    let layers = vec![
        Mixer::Mamba2 {
            d_state: 64,
            d_conv: 4,
            n_groups: 1,
        },
        Mixer::LightningAttn {
            decay: DecayKind::Scalar,
        },
        Mixer::Mla {
            d_latent: 512,
            d_rope: 64,
        },
    ];
    let mut cache = PagedKvCache::with_layers(8, layers);
    assert_eq!(cache.allocate_layer_block(1, 0).unwrap(), None);
    assert_eq!(cache.allocate_layer_block(1, 1).unwrap(), None);
    assert!(cache.allocate_layer_block(1, 2).unwrap().is_some());
    assert!(cache.blocks_for_layer(1, 0).is_none());
    assert!(cache.blocks_for_layer(1, 1).is_none());
    assert_eq!(cache.blocks_for_layer(1, 2).unwrap().len(), 1);
}

#[test]
fn test_refcount_and_cow_sharing() {
    let mut cache = PagedKvCache::new(4);
    let b0 = cache.allocate_block(1).unwrap();
    let b1 = cache.allocate_block(1).unwrap();
    assert_eq!(cache.ref_count(b0), 1);

    // Share prefix blocks with seq 2
    cache.share_prefix_blocks(2, &[b0, b1]).unwrap();
    assert_eq!(cache.ref_count(b0), 2);
    assert_eq!(cache.ref_count(b1), 2);
    assert_eq!(cache.free_block_count(), 2);

    // Freeing seq 1 keeps shared blocks alive for seq 2
    cache.free_sequence(1);
    assert_eq!(cache.ref_count(b0), 1);
    assert_eq!(cache.free_block_count(), 2);

    // Share again with seq 3, then COW on seq 3 block 1
    cache.share_prefix_blocks(3, &[b0, b1]).unwrap();
    assert_eq!(cache.ref_count(b1), 2);
    let new_b1 = cache.cow_block(3, 1).unwrap();
    assert_ne!(new_b1, b1);
    assert_eq!(cache.ref_count(b1), 1);
    assert_eq!(cache.ref_count(new_b1), 1);
}

#[test]
fn test_radix_tree_multitenant_split_pin_and_eviction() {
    let mut tree = RadixCacheTree::with_policy(EvictionPolicy::Lru);

    // Insert for tenant_a and test node splitting on partial prefix match
    tree.insert_for_tenant(
        "tenant_a",
        &[10, 20, 30, 40],
        &[
            PhysicalBlockId(0),
            PhysicalBlockId(1),
            PhysicalBlockId(2),
            PhysicalBlockId(3),
        ],
    );
    tree.insert_for_tenant(
        "tenant_a",
        &[10, 20, 50, 60],
        &[
            PhysicalBlockId(0),
            PhysicalBlockId(1),
            PhysicalBlockId(4),
            PhysicalBlockId(5),
        ],
    );

    // Tenant isolation: tenant_b cannot see tenant_a's prefix
    let (len_b, blocks_b) = tree.match_prefix_for_tenant("tenant_b", &[10, 20, 30, 40]);
    assert_eq!(len_b, 0);
    assert!(blocks_b.is_empty());

    // Exact matches on both branches of tenant_a after split
    let (len_a1, blocks_a1) = tree.match_prefix_for_tenant("tenant_a", &[10, 20, 30, 40]);
    assert_eq!(len_a1, 4);
    assert_eq!(
        blocks_a1,
        vec![
            PhysicalBlockId(0),
            PhysicalBlockId(1),
            PhysicalBlockId(2),
            PhysicalBlockId(3)
        ]
    );

    let (len_a2, blocks_a2) = tree.match_prefix_for_tenant("tenant_a", &[10, 20, 99]);
    assert_eq!(len_a2, 2);
    assert_eq!(blocks_a2, vec![PhysicalBlockId(0), PhysicalBlockId(1)]);

    // Pin [10, 20, 50, 60]; [10, 20, 30, 40] stays unpinned and is evicted
    assert!(tree.pin_for_tenant("tenant_a", &[10, 20, 50, 60]));
    // Access [10, 20, 30, 40] earlier than [10, 20, 50, 60]; evicting down to 4 blocks
    // should evict [30, 40] (2 blocks) and keep pinned [50, 60] + shared [10, 20] (4 blocks total)
    let evicted = tree.evict_until(4);
    assert_eq!(evicted, vec![PhysicalBlockId(2), PhysicalBlockId(3)]);

    // Trying to evict further respects pin
    let evicted2 = tree.evict_until(0);
    assert!(evicted2.is_empty());

    // Unpin and evict remaining
    assert!(tree.unpin_for_tenant("tenant_a", &[10, 20, 50, 60]));
    let evicted3 = tree.evict_until(0);
    assert_eq!(evicted3.len(), 4);

    let stats = tree.stats();
    assert_eq!(stats.total_cached_blocks, 0);
    assert!(stats.hits >= 2);
    assert!(stats.misses >= 1);
    assert!(stats.evictions >= 3);
}

#[test]
fn test_radix_tree_lfu_eviction_order() {
    let mut tree = RadixCacheTree::with_policy(EvictionPolicy::Lfu);
    tree.insert(&[1, 2], &[PhysicalBlockId(10)]);
    tree.insert(&[3, 4], &[PhysicalBlockId(20)]);

    // Touch [1, 2] several times so its frequency is higher than [3, 4],
    // even if [3, 4] is touched once last.
    tree.match_prefix(&[1, 2]);
    tree.match_prefix(&[1, 2]);
    tree.match_prefix(&[3, 4]);

    let evicted = tree.evict_until(1);
    assert_eq!(evicted, vec![PhysicalBlockId(20)]);
    assert_eq!(tree.match_prefix(&[1, 2]).0, 2);
}

#[test]
fn test_kivi_compression_roundtrip() {
    let head_dim = 4;
    let seq_len = 4;
    let k_in: Vec<f32> = (0..(seq_len * head_dim))
        .map(|i| (i as f32 - 7.5) * 0.4)
        .collect();
    let mut k_packed = vec![0u8; (seq_len / 2) * head_dim];
    let mut k_scales = vec![0.0_f32; head_dim];
    KiviCompressor::compress_k_per_channel(&k_in, head_dim, &mut k_packed, &mut k_scales);

    let mut k_out = vec![0.0_f32; seq_len * head_dim];
    KiviCompressor::decompress_k_per_channel(&k_packed, &k_scales, head_dim, seq_len, &mut k_out);
    for (i, (&orig, &rec)) in k_in.iter().zip(k_out.iter()).enumerate() {
        let sc = k_scales[i % head_dim];
        assert!((orig - rec).abs() <= sc * 0.5 + 1e-5);
    }

    let v_in = k_in.clone();
    let mut v_packed = vec![0u8; seq_len * (head_dim / 2)];
    let mut v_scales = vec![0.0_f32; seq_len];
    KiviCompressor::compress_v_per_token(&v_in, head_dim, &mut v_packed, &mut v_scales);

    let mut v_out = vec![0.0_f32; seq_len * head_dim];
    KiviCompressor::decompress_v_per_token(&v_packed, &v_scales, head_dim, seq_len, &mut v_out);
    for (i, (&orig, &rec)) in v_in.iter().zip(v_out.iter()).enumerate() {
        let sc = v_scales[i / head_dim];
        assert!((orig - rec).abs() <= sc * 0.5 + 1e-5);
    }
}

#[test]
fn test_resource_governor_state_machine_and_nvme_spill() {
    let spill_dir = std::env::temp_dir().join(format!("air_ice_gov_test_{}", std::process::id()));
    let spill = NvmeSpillManager::new(spill_dir.clone()).unwrap();
    let sinks = AttentionSinkManager::new(4, 16);
    let thresholds = GovernorThresholds {
        pressure_utilization: 0.70,
        spill_utilization: 0.90,
        recovery_utilization: 0.50,
    };
    let mut governor = ResourceGovernor::new(sinks, spill, thresholds);
    let mut cache = PagedKvCache::new(10);

    // 1. Optimal (< 70%)
    let mut payloads = Vec::new();
    for i in 0..5 {
        let b = cache.allocate_block(1).unwrap();
        payloads.push((b, vec![i as u8 + 10; 64]));
    }
    let rep1 = governor
        .enforce_budget(&mut cache, 1, 80, &payloads)
        .unwrap();
    assert_eq!(rep1.state, GovernorState::Optimal);
    assert_eq!(rep1.spilled_block_count, 0);

    // 2. Pressure (>= 70% and < 90%): 8/10 blocks used
    for i in 5..8 {
        let b = cache.allocate_block(1).unwrap();
        payloads.push((b, vec![i as u8 + 10; 64]));
    }
    let rep2 = governor
        .enforce_budget(&mut cache, 1, 80, &payloads)
        .unwrap();
    assert_eq!(rep2.state, GovernorState::Pressure);
    // Sink(4) + Window(16) = 20 active token indices
    assert_eq!(rep2.active_token_indices.len(), 20);

    // 3. Spilling (>= 90%): 9/10 blocks used -> spills non-sink blocks to NVMe and frees VRAM
    let b8 = cache.allocate_block(1).unwrap();
    payloads.push((b8, vec![99u8; 64]));
    let spilled_target = payloads[1].0; // idx 1 >= sink_blocks(1)
    let rep3 = governor
        .enforce_budget(&mut cache, 1, 80, &payloads)
        .unwrap();
    assert!(rep3.spilled_block_count >= 1);
    assert!(rep3.evicted_block_count >= 1);
    assert!(cache.utilization() < 0.90);

    // Verify real NVMe roundtrip of spilled block
    let restored = governor
        .restore_spilled_block(&cache, spilled_target)
        .unwrap();
    assert_eq!(restored, vec![11u8; 64]);

    // 4. Recovered (free blocks down to <= 50%) -> Optimal
    cache.free_sequence(1);
    assert_eq!(governor.evaluate_pressure(&cache), GovernorState::Recovered);
    assert_eq!(governor.evaluate_pressure(&cache), GovernorState::Optimal);

    let _ = std::fs::remove_dir_all(spill_dir);
}

#[test]
fn test_duo_attention_head_budget_savings() {
    let mut cache = PagedKvCache::new(64);
    let mut roles = Vec::with_capacity(32);
    for h in 0..32 {
        if h < 8 {
            roles.push(air_ice::HeadCacheRole::Retrieval);
        } else {
            roles.push(air_ice::HeadCacheRole::Streaming {
                sink_tokens: 4,
                local_window: 1024,
            });
        }
    }
    cache.set_head_roles(roles);
    let (full, retained, ratio) = cache.duo_kv_budget(32_768);
    assert_eq!(full, 32 * 32_768);
    assert_eq!(retained, 8 * 32_768 + 24 * 1028);
    assert!(
        ratio > 3.6,
        "expected >3.6x KV cut at 32K ctx, got {ratio:.2}x"
    );
}

#[test]
fn test_nvme_spill_direct_io_and_async_prefetch() {
    let dir = std::env::temp_dir().join(format!(
        "air_spill_prefetch_{}_{:?}",
        std::process::id(),
        std::thread::current().id()
    ));
    let _ = std::fs::remove_dir_all(&dir);
    let mut mgr = air_ice::NvmeSpillManager::new_with_direct_io(dir.clone(), true).unwrap();
    mgr.enable_prefetch();
    let payload: Vec<u8> = (0..4096).map(|i| (i % 251) as u8).collect();
    mgr.write_block_dma(0, &payload).unwrap();
    assert!(mgr.prefetch_block(0, payload.len()));
    let mut out = vec![0u8; payload.len()];
    // Retry briefly only to observe background prefetch hit or sync fallback cleanly.
    let _hit = mgr.take_prefetched_or_read(0, &mut out).unwrap();
    assert_eq!(out, payload);
    let _ = std::fs::remove_dir_all(&dir);
}
