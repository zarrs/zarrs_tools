use std::{fmt::Display, ops::Deref, str::FromStr};

use serde::{Deserialize, Serialize};

/// A list of values given on the command line as one comma-separated word, such as `1,2,3`.
///
/// A positional argument of this type takes exactly one word, so it can be followed by another positional argument.
/// It serialises as a plain list.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
#[serde(transparent)]
pub struct CommaSeparated<T>(pub Vec<T>);

impl<T> CommaSeparated<T> {
    /// Return the wrapped values.
    #[must_use]
    pub fn into_inner(self) -> Vec<T> {
        self.0
    }
}

impl<T> Deref for CommaSeparated<T> {
    type Target = Vec<T>;

    fn deref(&self) -> &Self::Target {
        &self.0
    }
}

impl<T: FromStr> FromStr for CommaSeparated<T>
where
    T::Err: Display,
{
    type Err = String;

    fn from_str(values: &str) -> Result<Self, Self::Err> {
        values
            .split(',')
            .map(|value| {
                value
                    .parse()
                    .map_err(|err| format!("invalid list element '{value}': {err}"))
            })
            .collect::<Result<_, _>>()
            .map(Self)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn comma_separated_parse() {
        let values: CommaSeparated<u64> = "1,2,3".parse().unwrap();
        assert_eq!(values.0, vec![1, 2, 3]);
        assert!("1,x".parse::<CommaSeparated<u64>>().is_err());
    }

    #[test]
    fn comma_separated_serde() {
        let values: CommaSeparated<f32> = serde_json::from_str("[0.5, 1.0]").unwrap();
        assert_eq!(values.0, vec![0.5, 1.0]);
        assert_eq!(serde_json::to_string(&values).unwrap(), "[0.5,1.0]");
    }
}
