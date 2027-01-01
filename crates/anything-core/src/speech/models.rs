//! The speech models that the program knows where to get, and the ones
//! that are on this computer.
//!
//! A model is a file that somebody else made and that is far too large to
//! be part of the program. So the program carries a short list of models
//! that were tried with it: for each, the address of one particular file,
//! its size and its SHA-256. Whoever fetches one (the window does, when
//! asked) can tell that what arrived is that file and no other.

use std::path::{Path, PathBuf};

use crate::config::{Config, DataPaths};

/// A speech model that the program knows where to get.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Offered {
    /// For people: "Parakeet v3".
    pub name: &'static str,
    /// The name of the file, which is also what the model is called once
    /// it is there.
    pub file: &'static str,
    /// Where the file is: one version of it, which never changes.
    pub url: &'static str,
    /// Its size in bytes.
    pub size: u64,
    /// Its SHA-256, in hexadecimal.
    pub sha256: &'static str,
    /// What it is good for, in a sentence.
    pub about: &'static str,
    /// The languages it understands, for people.
    pub languages: &'static str,
    /// Does it take a language to expect? One that does not works out the
    /// language of every piece itself.
    pub takes_language: bool,
    /// Roughly how much memory listening with it takes, in megabytes.
    pub memory_mb: u32,
    /// Who made it and under which licence it is passed on.
    pub credit: &'static str,
}

impl Offered {
    /// The SHA-256 as bytes.
    pub fn digest(&self) -> [u8; 32] {
        let mut digest = [0u8; 32];
        for (i, byte) in digest.iter_mut().enumerate() {
            *byte = u8::from_str_radix(&self.sha256[2 * i..2 * i + 2], 16).unwrap_or(0);
        }
        digest
    }

    /// Where the file is once it has been fetched.
    pub fn path(&self, paths: &DataPaths) -> PathBuf {
        paths.models_dir().join(self.file)
    }

    /// Is the file there, and of the size it should have? (Whether it is
    /// the right file was seen to when it was fetched.)
    pub fn is_installed(&self, paths: &DataPaths) -> bool {
        std::fs::metadata(self.path(paths))
            .is_ok_and(|metadata| metadata.is_file() && metadata.len() == self.size)
    }
}

/// The models on offer, the one to take when in doubt first.
///
/// All of them are conversions for transcribe.cpp that its makers
/// publish; the addresses name the version of each file that was tried
/// with this program. What is said about speed was measured on one
/// processor core, which is what a laptop gives to listening.
pub const OFFERED: &[Offered] = &[
    Offered {
        name: "Parakeet v3",
        file: "parakeet-tdt-0.6b-v3-Q4_K_M.gguf",
        url: "https://huggingface.co/handy-computer/parakeet-tdt-0.6b-v3-gguf/resolve/\
              d8d8c32cb2017c57e5307767343e97870f8a7f53/parakeet-tdt-0.6b-v3-Q4_K_M.gguf",
        size: 485_425_504,
        sha256: "b68557be1e3c40207fd7c4bd9d63f1d3316b963f15325bfb0cc16a8bb0ffd181",
        about: "Accurate and quick: the one to take if your languages are among its own.",
        languages: "25 European languages, English among them",
        takes_language: false,
        memory_mb: 1100,
        credit: "NVIDIA, CC BY 4.0",
    },
    Offered {
        name: "Whisper base",
        file: "whisper-base-Q8_0.gguf",
        url: "https://huggingface.co/handy-computer/whisper-base-gguf/resolve/\
              42fcd2077de47c36d779309e0e91b76ec620f56d/whisper-base-Q8_0.gguf",
        size: 84_962_880,
        sha256: "81c069428bc8a24551a8169cf31cf09bcfd9d4cf50389ae281323c9aa9648c81",
        about: "Small and quick, for clear speech; it mishears more than the others.",
        languages: "about 100 languages",
        takes_language: true,
        memory_mb: 200,
        credit: "OpenAI, Apache 2.0",
    },
    Offered {
        name: "Whisper small",
        file: "whisper-small-Q8_0.gguf",
        url: "https://huggingface.co/handy-computer/whisper-small-gguf/resolve/\
              4afdc7942ecf1997f359deae48a63506b062eac4/whisper-small-Q8_0.gguf",
        size: 269_751_136,
        sha256: "9b9c8811bbcc82a7766f0fb0925614bdacb0923b2cc630daeac17108b655b860",
        about: "Usually hears more exactly than Whisper base, and takes about four times as long.",
        languages: "about 100 languages",
        takes_language: true,
        memory_mb: 450,
        credit: "OpenAI, Apache 2.0",
    },
    Offered {
        name: "Whisper large v3 turbo",
        file: "whisper-large-v3-turbo-Q5_K_M.gguf",
        url: "https://huggingface.co/handy-computer/whisper-large-v3-turbo-gguf/resolve/\
              18ada752005f5fddef499256f9a458d0b37a203a/whisper-large-v3-turbo-Q5_K_M.gguf",
        size: 619_628_096,
        sha256: "06fc9923c09fb3ae878ea12c34d1be3ed18fad039ab14b4b045c7b6c40af56b2",
        about:
            "The most exact of the Whisper models and by far the slowest: it takes about as long \
                to listen as the recording lasts.",
        languages: "about 100 languages",
        takes_language: true,
        memory_mb: 800,
        credit: "OpenAI, MIT",
    },
];

/// The languages that a model can be told to expect, as the two letters
/// that the settings hold: the ones the program has a name for (see
/// [`crate::ocr::language_name`]). A model that knows more can be told
/// any of them on the command line.
pub const LANGUAGES: &[&str] = &[
    "af", "ar", "bg", "bn", "ca", "cs", "cy", "da", "de", "el", "en", "es", "et", "eu", "fa", "fi",
    "fr", "gl", "he", "hi", "hr", "hu", "id", "is", "it", "ja", "ko", "lt", "lv", "ms", "nl", "no",
    "pl", "pt", "ro", "ru", "sk", "sl", "sr", "sv", "ta", "th", "tr", "uk", "vi", "zh",
];

/// A speech model on this computer.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Installed {
    pub path: PathBuf,
    /// For people: the name of the file without its ending, or the name
    /// under which the program offers it.
    pub name: String,
    pub size: u64,
    /// The model on offer that this is, if it is one of them.
    pub offered: Option<&'static Offered>,
}

fn installed_at(path: &Path) -> Option<Installed> {
    let metadata = std::fs::metadata(path).ok().filter(|m| m.is_file())?;
    let file = path.file_name()?.to_string_lossy();
    let offered = OFFERED
        .iter()
        .find(|offered| offered.file.eq_ignore_ascii_case(&file) && offered.size == metadata.len());
    Some(Installed {
        path: path.to_path_buf(),
        name: offered.map_or_else(
            || {
                path.file_stem()
                    .map(|stem| stem.to_string_lossy().into_owned())
                    .unwrap_or_default()
            },
            |offered| offered.name.to_string(),
        ),
        size: metadata.len(),
        offered,
    })
}

/// The speech models that there are to choose from: those in the models
/// folder, by name, and before them the one that the configuration names
/// if it is somewhere else.
pub fn installed(config: &Config, paths: &DataPaths) -> Vec<Installed> {
    let mut models: Vec<Installed> = super::models_in(&paths.models_dir())
        .iter()
        .filter_map(|path| installed_at(path))
        .collect();
    models.sort_by_key(|model| model.name.to_lowercase());
    if !config.speech_model.is_empty() {
        let named = super::named_model(&config.speech_model, paths);
        if !models.iter().any(|model| model.path == named) {
            if let Some(model) = installed_at(&named) {
                models.insert(0, model);
            }
        }
    }
    models
}

/// The model that was listened with without being named, because it was
/// the only one in the models folder, now that `arrived` is in the folder
/// as well: how the configuration is to name it, so that it stays the one
/// to listen with. `None` where the configuration names a model already,
/// and where there was no model before, or more than one.
pub fn unnamed_before(config: &Config, paths: &DataPaths, arrived: &Offered) -> Option<String> {
    if !config.speech_model.is_empty() {
        return None;
    }
    let arrived = arrived.path(paths);
    let mut before = installed(config, paths)
        .into_iter()
        .filter(|model| model.path != arrived);
    match (before.next(), before.next()) {
        (Some(only), None) => Some(name_for(&only.path, paths)),
        _ => None,
    }
}

/// How the configuration names the model at `path`: one in the models
/// folder by the name of its file (see [`super::named_model`]), any other
/// by its path.
pub fn name_for(path: &Path, paths: &DataPaths) -> String {
    match (path.parent(), path.file_name()) {
        (Some(dir), Some(file)) if dir == paths.models_dir() => file.to_string_lossy().into_owned(),
        _ => path.to_string_lossy().into_owned(),
    }
}

/// The model that listening would use as the configuration stands: the
/// one it names, or the only one in the models folder.
pub fn chosen(config: &Config, paths: &DataPaths) -> Option<PathBuf> {
    if !config.speech_model.is_empty() {
        return Some(super::named_model(&config.speech_model, paths));
    }
    let mut found = super::models_in(&paths.models_dir());
    (found.len() == 1).then(|| found.remove(0))
}

/// [`chosen`], by a list of the models on this computer that was made
/// before ([`installed`]): for whoever shows that list, so that what is
/// said to be chosen is in it.
pub fn chosen_among(config: &Config, paths: &DataPaths, models: &[Installed]) -> Option<PathBuf> {
    if !config.speech_model.is_empty() {
        return Some(super::named_model(&config.speech_model, paths));
    }
    let dir = paths.models_dir();
    let mut there = models
        .iter()
        .filter(|model| model.path.parent() == Some(dir.as_path()));
    match (there.next(), there.next()) {
        (Some(only), None) => Some(only.path.clone()),
        _ => None,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn what_is_on_offer_can_be_fetched_and_told_apart() {
        let mut files = Vec::new();
        for offered in OFFERED {
            // One version of one file, over https, from where the makers
            // of the speech engine publish their models.
            assert!(
                offered
                    .url
                    .starts_with("https://huggingface.co/handy-computer/"),
                "{}",
                offered.url
            );
            let mut parts = offered.url.rsplit('/');
            assert_eq!(parts.next(), Some(offered.file), "{}", offered.url);
            let revision = parts.next().unwrap();
            assert_eq!(revision.len(), 40, "{}", offered.url);
            assert!(revision.bytes().all(|b| b.is_ascii_hexdigit()));
            assert_eq!(parts.next(), Some("resolve"));
            assert!(
                !offered.url.contains(char::is_whitespace),
                "{}",
                offered.url
            );
            assert!(offered.file.ends_with(".gguf"));
            assert_eq!(offered.sha256.len(), 64);
            assert!(offered
                .sha256
                .bytes()
                .all(|b| b.is_ascii_digit() || (b'a'..=b'f').contains(&b)));
            let again: String = offered
                .digest()
                .iter()
                .map(|byte| format!("{byte:02x}"))
                .collect();
            assert_eq!(again, offered.sha256);
            assert!(offered.size > 10 << 20, "{}", offered.name);
            assert!(!offered.about.is_empty() && !offered.credit.is_empty());
            files.push(offered.file.to_lowercase());
        }
        files.sort();
        files.dedup();
        assert_eq!(files.len(), OFFERED.len());
        for code in LANGUAGES {
            // Every one of them has a name.
            assert_ne!(crate::ocr::language_name(code), *code, "{code}");
        }
    }

    #[test]
    fn the_models_on_this_computer() {
        let tmp = tempfile::tempdir().unwrap();
        let paths = DataPaths::in_dir(tmp.path());
        let mut config = Config::default();
        assert!(installed(&config, &paths).is_empty());
        assert_eq!(chosen(&config, &paths), None);

        let dir = paths.models_dir();
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(dir.join("zebra-large.gguf"), b"model").unwrap();
        std::fs::write(dir.join("notes.txt"), b"not a model").unwrap();
        let found = installed(&config, &paths);
        assert_eq!(found.len(), 1);
        assert_eq!(found[0].name, "zebra-large");
        assert_eq!(found[0].size, 5);
        assert_eq!(found[0].offered, None);
        // The only one there is the one that listens.
        assert_eq!(chosen(&config, &paths), Some(dir.join("zebra-large.gguf")));
        assert_eq!(
            chosen_among(&config, &paths, &found),
            chosen(&config, &paths)
        );
        // By a list from before there was one, none is.
        assert_eq!(chosen_among(&config, &paths, &[]), None);

        // One under the name of a model on offer is that model only with
        // its size; it is not installed as far as the offer goes.
        let whisper = OFFERED.iter().find(|o| o.name == "Whisper base").unwrap();
        std::fs::write(whisper.path(&paths), b"cut short").unwrap();
        assert!(!whisper.is_installed(&paths));
        let found = installed(&config, &paths);
        assert_eq!(found.len(), 2);
        assert_eq!(found[0].name, "whisper-base-Q8_0");
        assert_eq!(found[0].offered, None);
        // Two, and none named: nothing listens.
        assert_eq!(chosen(&config, &paths), None);
        assert_eq!(chosen_among(&config, &paths, &found), None);
        // Which is why the one that was there is named when another
        // arrives; but only where that says which one it was.
        assert_eq!(
            unnamed_before(&config, &paths, whisper),
            Some("zebra-large.gguf".to_string())
        );
        let parakeet = &OFFERED[0];
        assert_eq!(unnamed_before(&config, &paths, parakeet), None);
        let named = Config {
            speech_model: "zebra-large.gguf".into(),
            ..Config::default()
        };
        assert_eq!(unnamed_before(&named, &paths, whisper), None);
        assert_eq!(chosen(&named, &paths), Some(dir.join("zebra-large.gguf")));

        // One that is somewhere else comes first.
        let elsewhere = tmp.path().join("my model.gguf");
        std::fs::write(&elsewhere, b"another").unwrap();
        config.speech_model = elsewhere.to_string_lossy().into_owned();
        let found = installed(&config, &paths);
        assert_eq!(
            found.iter().map(|m| m.name.as_str()).collect::<Vec<_>>(),
            ["my model", "whisper-base-Q8_0", "zebra-large"]
        );
        assert_eq!(chosen(&config, &paths), Some(elsewhere.clone()));
        // One that is named and in the folder is there once, whether it
        // is named by its path or, as the settings do, by its name.
        config.speech_model = dir.join("zebra-large.gguf").to_string_lossy().into_owned();
        assert_eq!(installed(&config, &paths).len(), 2);
        assert_eq!(
            name_for(&dir.join("zebra-large.gguf"), &paths),
            "zebra-large.gguf"
        );
        config.speech_model = "zebra-large.gguf".into();
        assert_eq!(installed(&config, &paths).len(), 2);
        assert_eq!(chosen(&config, &paths), Some(dir.join("zebra-large.gguf")));
        assert_eq!(
            name_for(&elsewhere, &paths),
            elsewhere.to_string_lossy().into_owned()
        );
        // One that is named and gone is not there to choose.
        std::fs::remove_file(&elsewhere).unwrap();
        config.speech_model = elsewhere.to_string_lossy().into_owned();
        assert_eq!(installed(&config, &paths).len(), 2);
    }
}
