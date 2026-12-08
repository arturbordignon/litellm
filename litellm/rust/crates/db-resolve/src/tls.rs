//! TLS settings in one form whichever dialect a url spells them in, and the pool's TLS mode they give.

use std::path::PathBuf;

use litellm_db::SslMode;

use crate::query::{Key, Query, SslModeText};

/// How quaint checks the server's certificate, as `sslaccept` spells it.
#[derive(Clone, Copy, Debug, PartialEq, Eq, strum::EnumString, strum::IntoStaticStr)]
#[strum(serialize_all = "snake_case")]
pub(crate) enum SslAccept {
    Strict,
    AcceptInvalidCerts,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Encryption {
    Off,
    IfOffered,
    Required,
}

/// The CAs a server's certificate is checked against, as libpq's `sslrootcert` spells them.
#[derive(Clone, Debug, PartialEq, Eq, strum::Display, strum::EnumString)]
#[strum(serialize_all = "snake_case")]
pub(crate) enum Roots {
    System,
    #[strum(default, transparent)]
    File(String),
}

impl Roots {
    fn file(self) -> Option<PathBuf> {
        match self {
            Self::System => None,
            Self::File(path) => Some(PathBuf::from(path)),
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Check {
    Chain,
    ChainAndHost,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct Verify {
    pub check: Check,
    pub roots: Roots,
}

/// What a url asks of TLS, whichever dialect spelled it.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct Tls {
    pub encryption: Encryption,
    pub verify: Option<Verify>,
}

impl Tls {
    /// libpq reads `sslrootcert=system` under any mode but `disable` as `verify-full` and refuses a weaker
    /// one, so reading it as `verify-full` fails closed the same way. A check against the system roots always
    /// covers the host, as libpq allows them only under `verify-full`.
    pub(crate) fn read(query: &Query) -> Self {
        let libpq_system_roots = query.get(Key::Sslcert).is_none()
            && query.get(Key::Sslrootcert).map(str::parse) == Some(Ok(Roots::System));
        let mode = match query.ssl_mode() {
            SslModeText::Disable => SslModeText::Disable,
            _ if libpq_system_roots => SslModeText::VerifyFull,
            mode => mode,
        };
        let libpq_check = match mode {
            SslModeText::VerifyCa => Some(Check::Chain),
            SslModeText::VerifyFull => Some(Check::ChainAndHost),
            SslModeText::Disable
            | SslModeText::Prefer
            | SslModeText::Require
            | SslModeText::Unknown => None,
        };
        let libpq_root_cert = query.get(Key::Sslrootcert);
        let strict = query.last(Key::Sslaccept).map_or(
            libpq_check.is_some() || libpq_root_cert.is_some(),
            |accept| accept.parse() != Ok(SslAccept::AcceptInvalidCerts),
        );
        let roots = match (query.get(Key::Sslcert), libpq_root_cert) {
            (Some(path), _) => Roots::File(path.to_owned()),
            (None, Some(text)) => text.parse().unwrap_or(Roots::System),
            (None, None) => Roots::System,
        };
        let check = match roots {
            Roots::System => Check::ChainAndHost,
            Roots::File(_) => libpq_check.unwrap_or(Check::ChainAndHost),
        };
        let verify = (strict && mode != SslModeText::Disable).then_some(Verify { check, roots });
        Self {
            encryption: encryption(mode, verify.is_some()),
            verify,
        }
    }

    pub(crate) fn needs_probe(&self) -> bool {
        self.encryption == Encryption::IfOffered && self.verify.is_some()
    }

    pub(crate) fn ssl(self, tls_offered: bool) -> (SslMode, Option<PathBuf>) {
        match (self.encryption, self.verify) {
            (Encryption::Off, _) => (SslMode::Disable, None),
            (Encryption::IfOffered, Some(_)) if !tls_offered => (SslMode::Disable, None),
            (_, Some(Verify { check, roots })) => (check.into(), roots.file()),
            (Encryption::IfOffered, None) => (SslMode::Prefer, None),
            (Encryption::Required, None) => (SslMode::Require, None),
        }
    }
}

fn encryption(mode: SslModeText, verified: bool) -> Encryption {
    match mode {
        SslModeText::Disable => Encryption::Off,
        SslModeText::Prefer => Encryption::IfOffered,
        SslModeText::Require | SslModeText::VerifyCa | SslModeText::VerifyFull => {
            Encryption::Required
        }
        SslModeText::Unknown if verified => Encryption::Required,
        SslModeText::Unknown => Encryption::IfOffered,
    }
}

impl From<Check> for SslModeText {
    fn from(check: Check) -> Self {
        match check {
            Check::Chain => Self::VerifyCa,
            Check::ChainAndHost => Self::VerifyFull,
        }
    }
}

impl From<Check> for SslMode {
    fn from(check: Check) -> Self {
        match check {
            Check::Chain => Self::VerifyCa,
            Check::ChainAndHost => Self::VerifyFull,
        }
    }
}
