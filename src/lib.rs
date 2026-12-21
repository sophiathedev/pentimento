#![feature(portable_simd)]
#![cfg_attr(target_arch = "aarch64", feature(stdarch_aarch64_prefetch))]

pub mod board;
pub mod eval;
pub mod perft;
pub mod search;
pub mod solver;
pub mod tt;
