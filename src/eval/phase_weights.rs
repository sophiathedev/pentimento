use super::BASE_WEIGHTS;

// Fit on 1,200 games with seed 64871 and the depth-10 teacher from 7a382fc.
// Positions below 16 empties retain the original weights after the XOT ranking check.
pub const PHASE_WEIGHTS: [[i32; 8]; 4] = [
    BASE_WEIGHTS,
    [14, 30, 6, 90, -24, -8, 4, 0],
    [10, 29, 9, 90, -26, -12, 4, 0],
    [13, 28, 9, 90, -24, -12, 4, 0],
];
