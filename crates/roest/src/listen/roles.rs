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

impl<T> Roles<T> {
    pub fn get(&self, role: Role) -> &T {
        match role {
            Role::Wake => &self.wake,
            Role::Submit => &self.submit,
            Role::Cancel => &self.cancel,
        }
    }

    pub fn get_mut(&mut self, role: Role) -> &mut T {
        match role {
            Role::Wake => &mut self.wake,
            Role::Submit => &mut self.submit,
            Role::Cancel => &mut self.cancel,
        }
    }

    pub fn each_ref(&self) -> Roles<&T> {
        Roles {
            wake: &self.wake,
            submit: &self.submit,
            cancel: &self.cancel,
        }
    }

    pub fn each_mut(&mut self) -> Roles<&mut T> {
        Roles {
            wake: &mut self.wake,
            submit: &mut self.submit,
            cancel: &mut self.cancel,
        }
    }

    pub fn map<U>(self, mut f: impl FnMut(Role, T) -> U) -> Roles<U> {
        Roles {
            wake: f(Role::Wake, self.wake),
            submit: f(Role::Submit, self.submit),
            cancel: f(Role::Cancel, self.cancel),
        }
    }
}

impl<T> IntoIterator for Roles<T> {
    type Item = (Role, T);
    type IntoIter = std::array::IntoIter<Self::Item, 3>;

    fn into_iter(self) -> Self::IntoIter {
        let Roles {
            wake,
            submit,
            cancel,
        } = self.map(|role, value| (role, value));
        [wake, submit, cancel].into_iter()
    }
}

/// A wake word is required. Either ending word can be left out.
pub struct Words {
    pub wake: crate::wake::Word,
    pub submit: Option<crate::wake::Word>,
    pub cancel: Option<crate::wake::Word>,
}

impl Words {
    pub fn wake_only(wake: crate::wake::Word) -> Self {
        Self {
            wake,
            submit: None,
            cancel: None,
        }
    }

    pub(super) fn by_role(self) -> Roles<Option<crate::wake::Word>> {
        Roles {
            wake: Some(self.wake),
            submit: self.submit,
            cancel: self.cancel,
        }
    }
}
