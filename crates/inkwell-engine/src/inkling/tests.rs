use super::staging::{ST_MIX, ST_MIX_SLICE, ST_VSCALAR, ST_VSLICE, ST_TOTSIZE};
use super::helpers::shared_swa_input;

#[test]
fn shared_swa_requires_unmodified_inputs_with_equal_weights() {
    assert!(shared_swa_input(Some([1; 3])));
    assert!(!shared_swa_input(None));
    assert!(!shared_swa_input(None));
    assert!(!shared_swa_input(Some([1, 2, 1])));
    assert!(!shared_swa_input(Some([1, 1, 2])));
}

#[test]
fn token_staging_covers_each_visit_without_overlap() {
    let arena = std::hint::black_box(ST_TOTSIZE);
    let mix = ST_MIX..ST_MIX + 48 * ST_MIX_SLICE;
    let scalars = ST_VSCALAR..ST_VSCALAR + 48 * ST_VSLICE;
    assert_eq!(mix.end, scalars.start);
    assert_eq!(scalars.end, arena);
    for v in 0..48 {
        assert!(mix.contains(&(mix.start + v * ST_MIX_SLICE)));
        assert!(scalars.contains(&(scalars.start + v * ST_VSLICE)));
    }
}
