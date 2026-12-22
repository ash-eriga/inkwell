use super::copy_2d_extent;

#[test]
fn copy_2d_extent_checks_pitch_and_row_bounds() {
    assert!(copy_2d_extent(8, 4, 2, 12).is_ok());
    assert!(copy_2d_extent(8, 4, 2, 11).is_err());
    assert!(copy_2d_extent(4, 4, 1, 4).is_ok());
    assert!(copy_2d_extent(3, 4, 1, 4).is_err());
    assert!(copy_2d_extent(usize::MAX, 4, 2, 8).is_err());
    // draft_batch.rs geometry: width rows into a compact plane from a 4x-strided plane.
    assert!(copy_2d_extent(2048, 2048, 4, 4 * 2048).is_ok());
    assert!(copy_2d_extent(8192, 2048, 4, 4 * 8192).is_ok());
    assert!(copy_2d_extent(4, 4, 0, 0).is_ok());
    assert!(copy_2d_extent(0, 0, 3, 0).is_ok());
    assert!(copy_2d_extent(4, 0, 3, 0).is_ok());
}
