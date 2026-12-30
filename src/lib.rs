//! CUDA sequence search and mapping. The legacy search API returns raw scores.
pub mod align;
pub mod annotation;
#[cfg(feature = "cuda")]
pub mod cuda;
pub mod db;
pub mod evalue;
pub mod fasta;
#[cfg(feature = "cuda")]
mod kernels;
pub mod locus;
pub mod memory;
pub mod primer;
pub mod search;
pub mod seed;
pub mod significance;
