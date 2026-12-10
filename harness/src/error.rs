use std::fmt;

pub type Result<T> = std::result::Result<T, LumeError>;

#[derive(Debug)]
pub enum LumeError {
    Io(std::io::Error),
    Sqlite(rusqlite::Error),
    Json(serde_json::Error),
    Compute(String),
    Validation(String),
    NotFound(String),
}

impl fmt::Display for LumeError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            LumeError::Io(e) => write!(f, "I/O error: {e}"),
            LumeError::Sqlite(e) => write!(f, "SQLite Vault error: {e}"),
            LumeError::Json(e) => write!(f, "JSON error: {e}"),
            LumeError::Compute(msg) => write!(f, "Compute backend error: {msg}"),
            LumeError::Validation(msg) => write!(f, "Validation error: {msg}"),
            LumeError::NotFound(msg) => write!(f, "Not found: {msg}"),
        }
    }
}

impl std::error::Error for LumeError {}

impl From<std::io::Error> for LumeError {
    fn from(value: std::io::Error) -> Self {
        Self::Io(value)
    }
}

impl From<rusqlite::Error> for LumeError {
    fn from(value: rusqlite::Error) -> Self {
        Self::Sqlite(value)
    }
}

impl From<serde_json::Error> for LumeError {
    fn from(value: serde_json::Error) -> Self {
        Self::Json(value)
    }
}
