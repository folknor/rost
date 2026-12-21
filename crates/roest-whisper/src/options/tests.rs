use super::*;

#[test]
fn audio_context_counts_positions_not_frames() {
    let fit = AudioContext::Fit {
        margin: 0,
        minimum: None,
    };
    assert_eq!(fit.positions(500).get(), 250);
    assert_eq!(fit.positions(501).get(), 251);
    assert_eq!(fit.positions(9000).get(), WINDOW_POSITIONS);
    assert_eq!(fit.positions(0).get(), 1);
    let wide = AudioContext::Fit {
        margin: 64,
        minimum: Some(300.try_into().expect("minimum")),
    };
    assert_eq!(wide.positions(500).get(), 314);
    assert_eq!(wide.positions(100).get(), 300);
    assert_eq!(AudioContext::Full.positions(1).get(), WINDOW_POSITIONS);
    let fixed = AudioContext::Positions(7.try_into().expect("fixed"));
    assert_eq!(fixed.positions(1).get(), 7);
    assert!(Positions::try_from(WINDOW_POSITIONS).is_ok());
    assert!(Positions::try_from(WINDOW_POSITIONS + 1).is_err());
    assert!(Positions::try_from(0).is_err());
}

#[test]
fn only_supported_beams_can_be_requested() {
    for width in 0..=u8::MAX {
        let parsed = width.to_string().parse::<BeamWidth>();
        assert_eq!(parsed.is_ok(), (1..=MAX_BEAM_WIDTH).contains(&width));
        assert_eq!(parsed.ok(), BeamWidth::try_from(width).ok());
    }
    assert_eq!("1".parse().ok(), Some(BeamWidth::GREEDY));
}

#[test]
fn a_long_ladder_bounds_storage_without_discarding_attempts() {
    let ladder = TemperatureLadder::new(vec![0.7; 40]).expect("temperatures");
    assert_eq!(ladder.as_slice().len(), 40);
    assert_eq!(ladder.batch_size(), FALLBACK_BATCH_CAP);
    assert_eq!(TemperatureLadder::OFF.batch_size(), 0);
}

#[test]
fn invalid_temperatures_and_thresholds_are_refused_at_construction() {
    for t in [0.0, -1.0, f32::INFINITY, f32::NEG_INFINITY, f32::NAN] {
        assert!(TemperatureLadder::new(vec![0.2, t]).is_err());
    }
    for t in [-0.1, 1.5, f32::NAN] {
        assert!(NoSpeechProb::new(t).is_err());
    }
    assert!(NoSpeechProb::new(0.0).is_ok());
    assert_eq!(NoSpeechProb::new(1.0).ok(), Some(NoSpeechProb::NEVER_DROP));
    assert!(AverageLogProb::new(f32::INFINITY).is_err());
    assert!(AverageLogProb::new(f32::NEG_INFINITY).is_err());
    assert!(AverageLogProb::new(f32::NAN).is_err());
    assert!(AverageLogProb::new(0.1).is_err());
    assert!(Entropy::new(f32::NAN).is_err());
    assert!(Entropy::new(-0.1).is_err());
}
