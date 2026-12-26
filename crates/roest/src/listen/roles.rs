/// What a word is for.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Role {
    /// Starts a recording.
    Wake,
    /// Ends a recording and keeps what was said.
    Submit,
    /// Ends a recording and drops what was said.
    Cancel,
}

impl Role {
    /// `"wake"`, `"submit"` or `"cancel"`.
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Wake => "wake",
            Self::Submit => "submit",
            Self::Cancel => "cancel",
        }
    }
}

/// One value for each role, in wake, submit, cancel order.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub struct Roles<T> {
    pub wake: T,
    pub submit: T,
    pub cancel: T,
}

// Keep named fields for callers and generate every traversal from the same keys.
macro_rules! role_access {
    ($($role:ident => $field:ident),+) => {
        impl<T> Roles<T> {
            pub fn get(&self, role: Role) -> &T {
                match role {
                    $(Role::$role => &self.$field),+
                }
            }

            pub fn get_mut(&mut self, role: Role) -> &mut T {
                match role {
                    $(Role::$role => &mut self.$field),+
                }
            }

            pub fn each_ref(&self) -> Roles<&T> {
                Roles { $($field: &self.$field),+ }
            }

            pub fn each_mut(&mut self) -> Roles<&mut T> {
                Roles { $($field: &mut self.$field),+ }
            }

            pub fn map<U>(self, mut f: impl FnMut(Role, T) -> U) -> Roles<U> {
                Roles { $($field: f(Role::$role, self.$field)),+ }
            }
        }

        impl<T> IntoIterator for Roles<T> {
            type Item = (Role, T);
            type IntoIter = std::array::IntoIter<Self::Item, 3>;

            fn into_iter(self) -> Self::IntoIter {
                [$( (Role::$role, self.$field) ),+].into_iter()
            }
        }
    };
}

role_access!(Wake => wake, Submit => submit, Cancel => cancel);

/// A wake word is required. Either ending word can be left out.
pub struct Words<T = crate::wake::Word> {
    pub wake: T,
    pub submit: Option<T>,
    pub cancel: Option<T>,
}

impl<T> Words<T> {
    pub fn wake_only(wake: T) -> Self {
        Self {
            wake,
            submit: None,
            cancel: None,
        }
    }

    pub(super) fn by_role(self) -> Roles<Option<T>> {
        Roles {
            wake: Some(self.wake),
            submit: self.submit,
            cancel: self.cancel,
        }
    }

    /// Load the configured words in role order, stopping at the first error.
    pub fn try_map<U, E>(self, mut f: impl FnMut(Role, T) -> Result<U, E>) -> Result<Words<U>, E> {
        let mut loaded = Roles::default();
        for (role, value) in self.by_role() {
            if let Some(value) = value {
                *loaded.get_mut(role) = Some(f(role, value)?);
            }
        }
        Ok(Words {
            wake: loaded.wake.expect("wake is required"),
            submit: loaded.submit,
            cancel: loaded.cancel,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn every_subset_round_trips_in_role_order() {
        for submit in [None, Some(Role::Submit)] {
            for cancel in [None, Some(Role::Cancel)] {
                let words = Words {
                    wake: Role::Wake,
                    submit,
                    cancel,
                };
                let mut visited = Vec::new();
                let loaded = words
                    .try_map(|role, value| {
                        assert_eq!(role, value);
                        visited.push(role);
                        Ok::<_, ()>(value)
                    })
                    .expect("load");
                let expected = [Some(Role::Wake), submit, cancel];
                assert_eq!(visited, expected.into_iter().flatten().collect::<Vec<_>>());
                let mut roles = loaded.by_role();
                for (key, value) in roles.each_mut() {
                    assert_eq!(value, &visited.contains(&key).then_some(key));
                }
                for ((key, value), expected) in roles.each_ref().into_iter().zip(expected) {
                    assert_eq!(*value, expected);
                    assert_eq!(roles.get(key), value);
                }
            }
        }
    }
}
