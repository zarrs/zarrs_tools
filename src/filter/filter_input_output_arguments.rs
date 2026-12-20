use std::{convert::Infallible, str::FromStr};

use serde::Deserialize;

use super::path_or_identifier::PathOrIdentifier;

/// A filter input or output path.
///
/// It is required on the command line, but may be omitted in a run configuration.
/// An omitted input is the output of the previous filter, and an omitted output is a temporary array.
#[derive(Debug, Clone, Default, Deserialize)]
#[serde(transparent)]
pub struct FilterPath(Option<PathOrIdentifier>);

impl FromStr for FilterPath {
    type Err = Infallible;

    fn from_str(path_or_id: &str) -> Result<Self, Self::Err> {
        Ok(Self(Some(path_or_id.parse()?)))
    }
}

#[derive(Debug, Clone, usage_rs::Args, Deserialize)]
pub struct FilterInputOutputArguments {
    /// Path to zarr input array.
    #[serde(default)]
    input: FilterPath,
    /// Path to zarr output array.
    #[serde(default)]
    output: FilterPath,
}

impl FilterInputOutputArguments {
    pub fn input(&self) -> &Option<PathOrIdentifier> {
        &self.input.0
    }

    pub fn output(&self) -> &Option<PathOrIdentifier> {
        &self.output.0
    }
}
