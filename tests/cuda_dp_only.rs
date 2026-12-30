//! Fixed CUDA answers, including the packed traceback. No reference aligner.
#![cfg(feature = "cuda")]

use gpublast::{
    align::{Extension, Scoring},
    cuda::{DpTask, GpuDp, GpuScanner},
    db, fasta,
};

#[derive(Default)]
struct Cases {
    queries: Vec<u8>,
    subject: String,
    tasks: Vec<DpTask>,
    answers: Vec<Extension>,
}

impl Cases {
    // Strings and expected operations are given in seed-outward order.
    fn add(&mut self, q: &str, s: &str, ops: &str, score: i64) {
        for forward in [false, true] {
            let first = |start, len| if forward { start } else { start + len - 1 };
            self.tasks.push(DpTask {
                q_first: first(self.queries.len(), q.len()) as u64,
                s_first: first(self.subject.len(), s.len()) as u64,
                n: q.len() as u32,
                m: s.len() as u32,
                radius: 0,
                forward,
            });
            let bases = q.bytes().map(|b| fasta::encode_base(b).unwrap_or(4));
            if forward {
                self.queries.extend(bases);
                self.subject.push_str(s);
            } else {
                self.queries.extend(bases.rev());
                self.subject.extend(s.chars().rev());
            }
            self.answers.push(Extension {
                q: ops.bytes().filter(|&op| op != b'D').count(),
                s: ops.bytes().filter(|&op| op != b'I').count(),
                score,
                ops: ops.as_bytes().to_vec(),
            });
        }
    }

    fn check(mut self, scoring: Scoring, x_drop: Option<i64>, radii: &[u32]) {
        let dir = tempfile::tempdir().unwrap();
        let input = dir.path().join("input.fa");
        let path = dir.path().join("db");
        std::fs::write(&input, format!(">subject\n{}\n", self.subject)).unwrap();
        db::build(&input, &path).unwrap();
        let database = db::load(&path).unwrap();
        let scanner = GpuScanner::new(&database, 0, 64).unwrap();
        for &radius in radii {
            let width = 2 * radius as usize + 1;
            let mut gpu = GpuDp::new(&scanner, &self.queries, width, scoring, x_drop).unwrap();
            for t in &mut self.tasks {
                t.radius = radius.min(t.n.max(t.m));
            }
            // Shrink and regrow the batch to exercise buffer reuse and tail warps.
            for count in [self.tasks.len(), 1, self.tasks.len() - 1] {
                let results = gpu.run(&self.tasks[..count]).unwrap();
                assert_eq!(results.len(), count);
                for (i, expected) in self.answers[..count].iter().enumerate() {
                    assert_eq!(
                        &results.extension(i),
                        expected,
                        "radius {radius}, X-drop {x_drop:?}, task {i} {:?}",
                        self.tasks[i]
                    );
                }
            }
        }
    }
}

#[test]
#[ignore = "requires CUDA hardware and embedded PTX or NVRTC"]
fn cuda_dp_known_answers() {
    let mut cases = Cases::default();
    cases.add("N", "N", "", 0);
    cases.add("A", "A", "=", 2);
    cases.add("ACG", "ACGTA", "===", 6);
    cases.add("ACGTA", "ACG", "===", 6);
    // The last three matches only tie the earlier best score.
    cases.add("AAGNCCC", "AATTCCC", "==", 4);
    let bases = "ACGT".repeat(1024);
    for n in [31, 32, 33, 2047, 2048, 2049, 4096] {
        cases.add(&bases[..n], &bases[..n], &"=".repeat(n), 2 * n as i64);
    }
    // A mismatch in the last 32-base group forces a full DP and traceback.
    let q = format!("{}N{}", &bases[..4064], &bases[4065..]);
    let ops = format!("{}X{}", "=".repeat(4064), "=".repeat(31));
    cases.add(&q, &bases, &ops, 2 * 4095 - 3);
    cases.check(Scoring::default(), None, &[0, 15, 16, 31, 32, 64, 255]);

    for drop in [0, 2, 3] {
        let mut cases = Cases::default();
        cases.add("ACGT", "ACGT", "====", 8);
        // A drop exactly equal to the threshold must not stop the extension.
        let (ops, score) = if drop < 3 {
            ("====", 8)
        } else {
            ("====X====", 13)
        };
        for (q, s) in [("N", "N"), ("A", "N"), ("N", "A"), ("A", "T")] {
            cases.add(&format!("ACGT{q}GGTA"), &format!("ACGT{s}GGTA"), ops, score);
        }
        cases.check(Scoring::default(), Some(drop), &[0, 1, 32]);
    }

    let mut gaps = Cases::default();
    let (a, t) = ("A".repeat(32), "T".repeat(34));
    let (l, r) = ("=".repeat(32), "=".repeat(34));
    let plain = format!("{a}{t}");
    let extra = format!("{a}CC{t}");
    gaps.add(&extra, &plain, &format!("{l}II{r}"), 125);
    gaps.add(&plain, &extra, &format!("{l}DD{r}"), 125);
    gaps.check(Scoring::default(), None, &[2, 16, 32, 64]);

    let mut ties = Cases::default();
    // X== and DD=== both score 1. The first endpoint has the lower column.
    ties.add("ACA", &format!("GCACA{}", "T".repeat(32)), "X==", 1);
    ties.check(
        Scoring {
            reward: 1,
            penalty: 1,
            gap_open: 1,
            gap_extend: 1,
            ..Scoring::default()
        },
        None,
        &[2, 15, 16, 31, 32],
    );
}
