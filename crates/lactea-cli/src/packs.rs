//! `fdrender packs`: install, update and remove the downloadable preset packs of
//! `lactea_host::packs` (the same store every lactea host uses).
//!
//! ```text
//! fdrender packs list
//! fdrender packs install cream-of-the-crop m0rf30
//! fdrender packs update
//! fdrender packs remove cream-of-the-crop
//! ```

use anyhow::{Context, Result, anyhow, bail};
use clap::{Parser, Subcommand};
use lactea_host::packs::{Catalog, PackSpec, PackStore, UreqFetch};
use std::io::{IsTerminal, Write};
use std::path::PathBuf;

#[derive(Parser, Debug)]
#[command(name = "fdrender packs", about = "Download and manage preset packs")]
pub struct PacksArgs {
    /// Folder the packs are installed into, one subfolder per pack. Default: `lactea/packs` below
    /// $XDG_DATA_HOME (else ~/.local/share); ~/Library/Application Support on macOS,
    /// %LOCALAPPDATA% on Windows.
    #[arg(long, value_name = "DIR", global = true)]
    dir: Option<PathBuf>,

    #[command(subcommand)]
    command: Cmd,
}

#[derive(Subcommand, Debug)]
enum Cmd {
    /// List the catalog and what is installed (`installed`, `outdated` or not installed).
    List,
    /// Download, verify and install packs by id.
    Install {
        #[arg(required = true, value_name = "ID")]
        ids: Vec<String>,
    },
    /// Install the pinned revision of every installed pack whose revision differs.
    Update,
    /// Delete an installed pack.
    Remove {
        #[arg(value_name = "ID")]
        id: String,
    },
}

/// `args` is the command line after the program name and the `packs` word.
pub fn run(args: impl Iterator<Item = String>) -> Result<()> {
    let args = PacksArgs::try_parse_from(std::iter::once("fdrender packs".to_string()).chain(args))
        .unwrap_or_else(|e| {
            // Exit 2 is reserved for preset-load failure (docs/engine.md): usage errors are 1, `--help` 0.
            let code = if e.use_stderr() { 1 } else { 0 };
            let _ = e.print();
            std::process::exit(code)
        });
    let root = match args.dir {
        Some(d) => d,
        None => PackStore::default_root()
            .ok_or_else(|| anyhow!("no home directory in the environment: pass --dir"))?,
    };
    let store = PackStore::new(root);
    let catalog = Catalog::builtin();
    match args.command {
        Cmd::List => list(&store, &catalog),
        Cmd::Install { ids } => {
            // Resolve every id first so a typo does not leave the others half done.
            let specs = ids
                .iter()
                .map(|id| find(&catalog, id))
                .collect::<Result<Vec<_>>>()?;
            for spec in specs {
                if store.is_current(spec) {
                    println!("{}: already installed", spec.id);
                } else {
                    install(&store, spec)?;
                }
            }
            Ok(())
        }
        Cmd::Update => {
            let mut updated = 0;
            for pack in store.installed() {
                let Some(spec) = catalog.get(&pack.id) else {
                    println!("{}: not in the catalog, left as is", pack.id);
                    continue;
                };
                if !store.is_current(spec) {
                    install(&store, spec)?;
                    updated += 1;
                }
            }
            if updated == 0 {
                println!("everything is up to date");
            }
            Ok(())
        }
        Cmd::Remove { id } => {
            store.remove(&id)?;
            println!("{id}: removed");
            Ok(())
        }
    }
}

fn find<'a>(catalog: &'a Catalog, id: &str) -> Result<&'a PackSpec> {
    catalog.get(id).ok_or_else(|| {
        let known: Vec<&str> = catalog.packs.iter().map(|p| p.id.as_str()).collect();
        anyhow!("unknown pack `{id}` (known: {})", known.join(", "))
    })
}

fn list(store: &PackStore, catalog: &Catalog) -> Result<()> {
    let installed = store.installed();
    println!("packs folder: {}", store.root().display());
    let width = catalog.packs.iter().map(|p| p.id.len()).max().unwrap_or(0);
    for spec in &catalog.packs {
        let state = match installed.iter().find(|p| p.id == spec.id) {
            Some(p) if p.rev == spec.rev => "installed",
            Some(_) => "outdated",
            None => "-",
        };
        let size = spec
            .size
            .map_or_else(String::new, |s| format!("{:.1} MB", s as f64 / 1e6));
        println!(
            "{:<width$}  {state:<9}  {size:>8}  {}  [{}]",
            spec.id, spec.name, spec.license
        );
    }
    for p in installed.iter().filter(|p| catalog.get(&p.id).is_none()) {
        println!("{:<width$}  installed  (not in the catalog)", p.id);
    }
    Ok(())
}

fn install(store: &PackStore, spec: &PackSpec) -> Result<()> {
    let tty = std::io::stderr().is_terminal();
    eprintln!("{}: downloading {}", spec.id, spec.archive_url());
    let mut last_pct = u64::MAX;
    let mut progress = |done: u64, total: Option<u64>| {
        if !tty {
            return;
        }
        let pct = total.filter(|t| *t > 0).map(|t| done * 100 / t);
        // Redraw on a new percentage only, not once per chunk.
        if pct.is_some() && pct == Some(last_pct) {
            return;
        }
        last_pct = pct.unwrap_or(0);
        let _ = match pct {
            Some(p) => write!(std::io::stderr(), "\r  {p}%"),
            None => write!(std::io::stderr(), "\r  {} KB", done / 1000),
        };
    };
    let result = store.install(spec, &UreqFetch, &mut progress);
    if tty {
        eprintln!();
    }
    let pack = result.with_context(|| format!("installing {}", spec.id))?;
    let n: usize = pack
        .preset_dirs
        .iter()
        .map(|d| lactea_host::scan_presets(d, true).len())
        .sum();
    if n == 0 && spec.textures.is_empty() {
        // Leaving the empty pack installed would make a retry report "already installed".
        store.remove(&pack.id)?;
        bail!("{}: the archive holds no presets", spec.id);
    }
    println!(
        "{}: installed {} preset(s) at {}",
        pack.id,
        n,
        pack.dir.display()
    );
    if spec.license.eq_ignore_ascii_case("unknown") {
        println!("{}: the repository states no license", pack.id);
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_the_documented_commands() {
        let p =
            |a: &[&str]| PacksArgs::try_parse_from(std::iter::once("p").chain(a.iter().copied()));
        assert!(matches!(p(&["list"]).unwrap().command, Cmd::List));
        let a = p(&["install", "a", "b", "--dir", "/x"]).unwrap();
        assert_eq!(a.dir, Some(PathBuf::from("/x")));
        assert!(matches!(a.command, Cmd::Install { ids } if ids == ["a", "b"]));
        assert!(matches!(p(&["update"]).unwrap().command, Cmd::Update));
        assert!(matches!(
            p(&["remove", "a"]).unwrap().command,
            Cmd::Remove { .. }
        ));
        assert!(p(&["install"]).is_err());
    }
}
