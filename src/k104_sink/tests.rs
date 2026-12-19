use std::collections::BTreeMap;
use std::time::{Duration, Instant};

use thunderobot_k104_rgb::key_slot;

use super::{kb_state_color, AgentsConfig, K104StatusConfig, K104StatusSink};
use crate::reader::ConvRecord;

#[test]
fn periodic_refresh_and_on_wake() {
    let mut sink = K104StatusSink::new(K104StatusConfig::default(), AgentsConfig::default());
    let white = [(255, 255, 255); 126];
    let t0 = Instant::now();
    let mut count = 0usize;

    sink.apply_frame_with(white, t0, |_| {
        count += 1;
        Ok(())
    });
    assert_eq!(count, 1);

    sink.apply_frame_with(white, t0 + Duration::from_secs(1), |_| {
        count += 1;
        Ok(())
    });
    assert_eq!(count, 1);

    sink.apply_frame_with(white, t0 + Duration::from_millis(3100), |_| {
        count += 1;
        Ok(())
    });
    assert_eq!(count, 2);

    sink.on_wake();
    sink.apply_frame_with(white, t0 + Duration::from_millis(3200), |_| {
        count += 1;
        Ok(())
    });
    assert_eq!(count, 3);
}

#[test]
fn sticky_local_slots_and_cloud_buckets() {
    let mut sink = K104StatusSink::new(K104StatusConfig::default(), AgentsConfig::default());
    let records = vec![
        ConvRecord {
            id: "c1".into(),
            state: "running".into(),
            ts: 100.0,
            model: "Gemini 4 Neon".into(),
            active_tools: BTreeMap::new(),
        },
        ConvRecord {
            id: "c2".into(),
            state: "waiting".into(),
            ts: 99.0,
            model: "Argon".into(),
            active_tools: BTreeMap::new(),
        },
    ];
    let mut local = BTreeMap::new();
    local.insert("slot-a".into(), "ollama_fast".into());
    local.insert("slot-b".into(), "ollama_heavy".into());

    let frame = sink.build_frame(&records, Some(100.0), &local, true);
    assert_eq!(frame[key_slot("num+").unwrap()], kb_state_color("running").unwrap());
    assert_eq!(frame[key_slot("num0").unwrap()], kb_state_color("waiting").unwrap());
    assert_eq!(frame[key_slot("num7").unwrap()], kb_state_color("ollama_fast").unwrap());
    assert_eq!(frame[key_slot("num8").unwrap()], kb_state_color("ollama_heavy").unwrap());

    local.remove("slot-a");
    let frame2 = sink.build_frame(&[], Some(101.0), &local, true);
    assert_eq!(frame2[key_slot("num7").unwrap()], (255, 255, 255));
    assert_eq!(frame2[key_slot("num8").unwrap()], kb_state_color("ollama_heavy").unwrap());
}

#[test]
fn gemini_model_buckets_and_ollama_util_color() {
    assert_eq!(K104StatusSink::classify_cloud_bucket("gemini-helium-medium"), "helium");
    assert_eq!(K104StatusSink::classify_cloud_bucket("Gemini Helium (High)"), "helium");
    assert_eq!(K104StatusSink::classify_cloud_bucket("gemini-4-hydrogen-high"), "hydrogen");
    assert_eq!(K104StatusSink::classify_cloud_bucket("gemini-4-neon-xhigh"), "neon");
    assert_eq!(K104StatusSink::classify_cloud_bucket("Orchestrator (Neon)"), "neon");
    assert_eq!(K104StatusSink::classify_cloud_bucket("gemini-4-carbon-high"), "argon_carbon");
    assert_eq!(K104StatusSink::classify_cloud_bucket("Orchestrator (Carbon)"), "argon_carbon");

    let mut sink = K104StatusSink::new(K104StatusConfig::default(), AgentsConfig::default());
    let records = vec![
        ConvRecord {
            id: "he1".into(),
            state: "running".into(),
            ts: 200.0,
            model: "gemini-helium-medium".into(),
            active_tools: BTreeMap::new(),
        },
        ConvRecord {
            id: "hy1".into(),
            state: "running".into(),
            ts: 200.0,
            model: "gemini-4-hydrogen-high".into(),
            active_tools: BTreeMap::new(),
        },
    ];
    let mut local = BTreeMap::new();
    local.insert("embed-slot".into(), "ollama_util".into());

    let frame = sink.build_frame(&records, Some(200.0), &local, true);
    assert_eq!(frame[key_slot("numlock").unwrap()], kb_state_color("running").unwrap());
    assert_eq!(frame[key_slot("num-").unwrap()], kb_state_color("running").unwrap());
    assert_eq!(frame[key_slot("num.").unwrap()], (255, 230, 0));

    // Utility slot stays sticky on num. when transitioning to local_done
    local.insert("embed-slot".into(), "local_done".into());
    let frame2 = sink.build_frame(&[], Some(201.0), &local, true);
    assert_eq!(frame2[key_slot("num.").unwrap()], (0, 255, 60));
    assert_eq!(frame2[key_slot("num7").unwrap()], (255, 255, 255));
}
