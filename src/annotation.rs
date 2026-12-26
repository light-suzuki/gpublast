//! Optional annotation sidecars. GFF3 overlaps never establish correspondence.
use crate::{db::Manifest, primer::DbReport, search::SearchResult};
use anyhow::{bail, ensure, Context, Result};
use serde::{Deserialize, Serialize};
use std::{
    collections::{BTreeMap, BTreeSet},
    fs::File,
    io::{BufRead, BufReader, Write},
    path::{Path, PathBuf},
};

#[derive(Deserialize, Serialize, Debug)]
#[serde(deny_unknown_fields)]
pub struct Target {
    pub locus: String,
    pub subject: String,
    pub start: u64,
    pub end: u64,
    /// External correspondence assertion, independent of GFF3 overlaps.
    pub verified: bool,
}

impl Target {
    pub fn contains(&self, subject: &str, start: u64, end: u64) -> bool {
        self.subject == subject && self.start <= start && end <= self.end
    }
}

#[derive(Deserialize, Serialize, Default)]
#[serde(deny_unknown_fields)]
struct Reference {
    db: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    version: Option<String>,
    #[serde(default, skip_serializing)]
    gff3: Option<PathBuf>,
    #[serde(default, skip_serializing, deserialize_with = "unique_keys")]
    aliases: BTreeMap<String, String>,
    #[serde(default, deserialize_with = "unique_keys")]
    targets: BTreeMap<String, Vec<Target>>,
    #[serde(skip)]
    features: BTreeMap<String, Vec<Feature>>,
}

// A repeated key must not silently replace a different locus or alias.
fn unique_keys<'de, D, T>(de: D) -> Result<BTreeMap<String, T>, D::Error>
where
    D: serde::Deserializer<'de>,
    T: Deserialize<'de>,
{
    struct Unique<T>(std::marker::PhantomData<T>);
    impl<'de, T: Deserialize<'de>> serde::de::Visitor<'de> for Unique<T> {
        type Value = BTreeMap<String, T>;
        fn expecting(&self, fmt: &mut std::fmt::Formatter) -> std::fmt::Result {
            fmt.write_str("an object with unique keys")
        }
        fn visit_map<A: serde::de::MapAccess<'de>>(
            self,
            mut map: A,
        ) -> Result<Self::Value, A::Error> {
            let mut result = BTreeMap::new();
            while let Some((key, value)) = map.next_entry()? {
                if result.insert(key, value).is_some() {
                    return Err(serde::de::Error::custom("duplicate alias or target key"));
                }
            }
            Ok(result)
        }
    }
    de.deserialize_map(Unique(std::marker::PhantomData))
}

struct Feature {
    start: u64,
    end: u64,
    max_end: u64,
    id: String,
    strand: String,
    gene: bool,
}

fn token(value: &str) -> bool {
    !value.is_empty() && !value.contains(char::is_whitespace)
}

impl Reference {
    fn load(&mut self, manifest: &Manifest, root: &Path) -> Result<()> {
        let lengths: BTreeMap<_, _> = manifest
            .sequences
            .iter()
            .map(|s| (s.id.as_str(), s.length))
            .collect();
        for (alias, subject) in &self.aliases {
            ensure!(
                token(alias)
                    && lengths.contains_key(subject.as_str())
                    && !lengths.contains_key(alias.as_str()),
                "invalid or conflicting alias {alias}"
            );
        }
        for (name, targets) in &mut self.targets {
            ensure!(token(name), "invalid query or pair name");
            for t in targets {
                if let Some(subject) = self.aliases.get(&t.subject) {
                    t.subject.clone_from(subject);
                }
                ensure!(
                    token(&t.locus)
                        && t.start > 0
                        && t.start <= t.end
                        && lengths
                            .get(t.subject.as_str())
                            .is_some_and(|&len| t.end <= len),
                    "invalid target {name} in {}",
                    self.db
                );
            }
        }
        let Some(path) = &self.gff3 else {
            return Ok(());
        };
        ensure!(
            self.version.as_deref().is_some_and(token),
            "annotation version required"
        );
        let file =
            File::open(root.join(path)).with_context(|| format!("opening {}", path.display()))?;
        for (i, line) in BufReader::new(file).lines().enumerate() {
            let line = line?;
            if line == "##FASTA" {
                break;
            }
            if line.starts_with('#') || line.is_empty() {
                continue;
            }
            let fields: Vec<_> = line.split('\t').collect();
            let n = i + 1;
            ensure!(fields.len() == 9, "expected nine GFF3 columns on line {n}");
            let gene = matches!(fields[2], "gene" | "pseudogene");
            if !gene && fields[2] != "transcript" && !fields[2].ends_with("RNA") {
                continue;
            }
            let subject = self
                .aliases
                .get(fields[0])
                .map_or(fields[0], String::as_str);
            let Some(length) = lengths.get(subject) else {
                bail!("unknown GFF3 contig {subject} on line {n}; check aliases");
            };
            let start = fields[3].parse::<u64>()?;
            let end = fields[4].parse::<u64>()?;
            ensure!(
                start > 0 && start <= end && end <= *length,
                "invalid GFF3 span on line {n}"
            );
            ensure!(
                matches!(fields[6], "+" | "-" | "." | "?"),
                "invalid strand on line {n}"
            );
            let id = fields[8]
                .split(';')
                .find_map(|a| a.strip_prefix("ID="))
                .filter(|s| token(s))
                .with_context(|| format!("missing GFF3 ID on line {n}"))?;
            self.features
                .entry(subject.to_string())
                .or_default()
                .push(Feature {
                    start,
                    end,
                    max_end: end,
                    id: id.into(),
                    strand: fields[6].into(),
                    gene,
                });
        }
        for features in self.features.values_mut() {
            features.sort_unstable_by_key(|f| f.start);
            let mut max_end = 0;
            for f in features {
                max_end = max_end.max(f.end);
                f.max_end = max_end;
            }
        }
        Ok(())
    }
}

#[derive(Default)]
pub struct Annotations {
    root: PathBuf,
    references: BTreeMap<String, Reference>,
}

impl Annotations {
    pub fn read(path: Option<&Path>, labels: &[&str]) -> Result<Self> {
        let Some(path) = path else {
            return Ok(Self::default());
        };
        let refs: Vec<Reference> = serde_json::from_reader(BufReader::new(File::open(path)?))?;
        let mut references = BTreeMap::new();
        for r in refs {
            ensure!(labels.contains(&r.db.as_str()), "unknown DB label {}", r.db);
            ensure!(
                references.insert(r.db.clone(), r).is_none(),
                "duplicate reference"
            );
        }
        Ok(Self {
            root: path.parent().unwrap_or(Path::new(".")).into(),
            references,
        })
    }

    pub fn load(&mut self, label: &str, manifest: &Manifest) -> Result<()> {
        if let Some(r) = self.references.get_mut(label) {
            r.load(manifest, &self.root)?;
        }
        Ok(())
    }

    /// Export canonical target coordinates without local file paths or raw GFF.
    pub fn export(&self, out: &mut dyn Write) -> Result<()> {
        serde_json::to_writer_pretty(&mut *out, &self.references.values().collect::<Vec<_>>())?;
        writeln!(out)?;
        Ok(())
    }

    pub fn targets(&self, label: &str, name: &str) -> &[Target] {
        self.references
            .get(label)
            .and_then(|r| r.targets.get(name))
            .map_or(&[], Vec::as_slice)
    }

    fn row(
        &self,
        out: &mut dyn Write,
        label: &str,
        name: &str,
        subject: &str,
        a: u64,
        b: u64,
    ) -> Result<()> {
        let (start, end) = (a.min(b), a.max(b));
        let reference = self.references.get(label);
        let mut genes = BTreeSet::new();
        let mut transcripts = BTreeSet::new();
        if let Some(features) = reference.and_then(|r| r.features.get(subject)) {
            let limit = features.partition_point(|f| f.start <= end);
            for f in features[..limit]
                .iter()
                .rev()
                .take_while(|f| f.max_end >= start)
            {
                if f.end >= start {
                    let ids = if f.gene { &mut genes } else { &mut transcripts };
                    ids.insert((&f.id, &f.strand));
                }
            }
        }
        let version = reference
            .filter(|r| r.gff3.is_some())
            .and_then(|r| r.version.as_deref())
            .unwrap_or("-");
        let targets = self.targets(label, name);
        let membership = match targets {
            [] => "unknown",
            [t] if t.contains(subject, start, end) => "inside",
            [_] => "outside",
            _ => "ambiguous",
        };
        let inside: Vec<_> = targets
            .iter()
            .filter(|t| t.contains(subject, start, end))
            .map(|t| &t.locus)
            .collect();
        writeln!(
            out,
            "{label}\t{name}\t{subject}\t{start}\t{end}\t{version}\t{}\t{}\t{membership}\t{}",
            serde_json::to_string(&genes)?,
            serde_json::to_string(&transcripts)?,
            serde_json::to_string(&inside)?
        )?;
        Ok(())
    }

    pub fn write_hits(&self, out: &mut dyn Write, db: &str, result: &SearchResult) -> Result<()> {
        writeln!(out, "{HEADER}")?;
        for h in &result.hits {
            self.row(out, db, &h.query_id, &h.subject_id, h.sstart, h.send)?;
        }
        Ok(())
    }

    pub fn write_products(
        &self,
        out: &mut dyn Write,
        set: &crate::primer::PrimerSet,
        reports: &[DbReport],
    ) -> Result<()> {
        writeln!(out, "{HEADER}")?;
        for r in reports {
            for (pair, result) in set.pairs.iter().zip(&r.pairs) {
                for p in &result.products {
                    self.row(
                        out,
                        &r.label,
                        &pair.name,
                        &r.subjects[p.subject as usize],
                        p.start + 1,
                        p.end,
                    )?;
                }
            }
        }
        Ok(())
    }
}

const HEADER: &str = "db\tname\tsubject\tstart\tend\tannotation_version\tgenes\ttranscripts\ttarget_membership\tcontained_loci";
