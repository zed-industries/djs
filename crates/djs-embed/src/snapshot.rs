//! Snapshots (feature `snapshot`): a call waiting on async host calls, written out and
//! continued in a new instance, possibly in another process or by a later build.

use std::sync::OnceLock;
use std::time::Instant;

use djs_core::value::Value as Raw;
use djs_core::vm::IMPORT_FN_ID;
use djs_core::vm::snapshot::{BaseInfo, HostNames, HostValues, SnapshotOptions};

use crate::image::vm_options;
use crate::instance::Call;
use crate::module::Export;
use crate::{CallId, Error, Image, Instance, Limits};

/// A call continued from a snapshot ([`Image::resume`]).
pub struct Resumed {
    pub instance: Instance,
    /// The async host calls the call waits on, oldest first.
    pub calls: Vec<CallId>,
    /// The host's data, as given to [`Instance::snapshot`].
    pub data: String,
}

/// The name a snapshot gives the handle of the call's entry value.
const ENTRY: &str = "djs-embed.entry";

/// The name a snapshot gives the host function `import()` calls, which the module
/// registry holds.
const IMPORT: &str = "djs-embed.import";

impl Instance {
    /// The current call as a snapshot, while it waits on async host calls only: after
    /// [`crate::Step::Wait`], before any of them is answered. `data` is the host's own state of
    /// the call, such as which open call does which work, which [`Image::resume`] gives
    /// back. The call goes on here as before. Fails with [`Error::Snapshot`] when the call
    /// is not waiting, or holds what a snapshot cannot: a `WeakRef`, a written builtin.
    pub fn snapshot(&mut self, data: &str) -> Result<Vec<u8>, Error> {
        let Some(Call {
            entry: Some(entry),
            result: None,
            over: false,
            fuel_used,
            ..
        }) = &self.call
        else {
            return Err(Error::Snapshot("no call is waiting".into()));
        };
        let base = base(self.image.frozen_builtins())?;
        let functions = host_functions(&self.image)
            .into_iter()
            .map(|(id, module, name)| (id, identity(module, name)))
            .chain([(IMPORT_FN_ID, IMPORT.to_owned())])
            .collect();
        let host = HostNames {
            functions,
            values: Vec::new(),
            handles: vec![(ENTRY.into(), self.vm.heap().get_handle(*entry))],
            data: format!("{fuel_used}\n{data}"),
        };
        let opts = SnapshotOptions {
            sources: true,
            host: Some(host),
        };
        self.guard(|vm| vm.snapshot_with(base, &opts))?
            .map_err(|e| Error::Snapshot(e.0.join("; ")))
    }

    /// [`Image::resume`].
    pub(crate) fn resume(image: Image, limits: Limits, snapshot: &[u8]) -> Result<Resumed, Error> {
        let base = base(image.frozen_builtins())?;
        let mut instance = Instance::new(image.clone(), limits)?;
        let functions = host_functions(&image);
        let loaded = instance.guard(|vm| {
            let mut found = Vec::with_capacity(functions.len());
            for &(id, module, name) in &functions {
                let value = match module {
                    Some(key) => vm
                        .module_export(key, name)
                        .map_err(|_| Error::OutOfMemory)?,
                    None => vm.global_path(name),
                };
                let identity = identity(module, name);
                let Some(value) = value else {
                    return Err(Error::Usage(format!("the image has no {identity}")));
                };
                found.push((identity, id, value));
            }
            let functions: Vec<(&str, u32, Raw)> = found
                .iter()
                .map(|(identity, id, value)| (identity.as_str(), *id, *value))
                .chain([(IMPORT, IMPORT_FN_ID, vm.dynamic_import_function())])
                .collect();
            let host = HostValues {
                functions: &functions,
                values: &[],
            };
            vm.load_snapshot(base, snapshot, &[], &host)
                .map_err(|e| Error::Snapshot(e.0.join("; ")))
        })??;
        let entry = loaded
            .handles
            .iter()
            .find(|(name, _)| name == ENTRY)
            .map(|(_, handle)| *handle);
        let host_data = loaded
            .data
            .split_once('\n')
            .and_then(|(fuel_used, data)| Some((fuel_used.parse().ok()?, data)));
        let (Some(entry), Some((fuel_used, data))) = (entry, host_data) else {
            return Err(Error::Snapshot("not a snapshot of a djs-embed call".into()));
        };
        instance.call = Some(Call {
            deadline: limits.deadline.map(|d| Instant::now() + d),
            fuel_used,
            entry: Some(entry),
            result: None,
            over: false,
        });
        Ok(Resumed {
            calls: loaded.calls.into_iter().map(CallId).collect(),
            data: data.to_owned(),
            instance,
        })
    }
}

/// What snapshots of an image's instances are written against: the base image, made
/// once per frozen-builtins setting.
fn base(frozen_builtins: bool) -> Result<&'static BaseInfo, Error> {
    static BASES: [OnceLock<Result<BaseInfo, String>>; 2] = [OnceLock::new(), OnceLock::new()];
    BASES[usize::from(frozen_builtins)]
        .get_or_init(|| BaseInfo::new(djs_prelude::BASE, vm_options(64 << 20, frozen_builtins)))
        .as_ref()
        .map_err(|e| Error::Snapshot(e.clone()))
}

/// An image's host functions: id, the key of the synthetic module that exports it
/// (`None`: a global) and name.
fn host_functions(image: &Image) -> Vec<(u32, Option<&str>, &str)> {
    let globals = image.host_fns().iter().map(|f| (f.id(), None, f.name()));
    let exports = image.modules().iter().flat_map(|m| {
        m.exports.iter().filter_map(|e| match e {
            Export::Fn(f) => Some((f.id(), Some(m.key.as_str()), f.name())),
            Export::Data(..) => None,
        })
    });
    globals.chain(exports).collect()
}

/// How a snapshot names a host function: a global by its name, a module's export as
/// `key#name`.
fn identity(module: Option<&str>, name: &str) -> String {
    match module {
        Some(key) => format!("{key}#{name}"),
        None => name.to_owned(),
    }
}
