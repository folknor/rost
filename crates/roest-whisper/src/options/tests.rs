use super::*;

#[test]
fn audio_context_fits_whole_positions_plus_the_margin() {
    let length = |context: AudioContext, frames| context.length(Frames::new(frames));
    let positions = |context, frames| length(context, frames).positions().get();
    let fit = AudioContext::Fit {
        margin: Positions::default(),
        minimum: None,
    };
    assert_eq!(positions(fit, 500), 250);
    assert_eq!(positions(fit, 501), 251);
    assert_eq!(length(fit, 9000), ContextLength::FULL);
    assert_eq!(positions(fit, 0), 1);
    let wide = AudioContext::Fit {
        margin: Positions::new(64),
        minimum: Some(300.try_into().expect("minimum")),
    };
    assert_eq!(positions(wide, 500), 314);
    assert_eq!(positions(wide, 100), 300);
    assert_eq!(length(AudioContext::Full, 1), ContextLength::FULL);
    let fixed = AudioContext::Fixed(7.try_into().expect("fixed"));
    assert_eq!(positions(fixed, 1), 7);
}

#[test]
fn only_supported_beams_can_be_requested() {
    for width in 0..=u8::MAX {
        let parsed = width.to_string().parse::<BeamWidth>();
        assert_eq!(parsed.is_ok(), (1..=BeamWidth::MAX.get()).contains(&width));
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
