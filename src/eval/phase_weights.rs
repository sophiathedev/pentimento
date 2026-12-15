use super::BASE_WEIGHTS;

// Fit on 1,200 seeded self-play games using the depth-7 teacher from 844ec07.
pub(super) const PHASE_WEIGHTS: [[i32; 8]; 4] = [
    BASE_WEIGHTS,
    BASE_WEIGHTS,
    [13, 29, 6, 90, -23, -8, 4, 0],
    [14, 28, 6, 90, -22, -8, 4, 0],
];
