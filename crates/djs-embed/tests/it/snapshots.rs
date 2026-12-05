//! Snapshots: a waiting call written out and continued in a new instance.

use djs_embed::{CallId, Data, Error, HostFn, Image, Instance, Limits, Source, Step, Value};

const READ: u32 = 1;
const PRINT: u32 = 2;

/// An image whose module exports `main`, which reads two files at once with the async
/// host function `read` and prints with the sync `print`.
fn image(program: &str) -> Image {
    Image::builder()
        .host_fn(HostFn::asynchronous(READ, "read"))
        .host_fn(HostFn::sync(PRINT, "print"))
        .source(Source::typescript_module("program.ts", program))
        .build()
        .unwrap_or_else(|e| panic!("{e}"))
}

const PROGRAM: &str = r#"
export async function main(): Promise<string[]> {
    const seen: string[] = [];
    const [a, b] = await Promise.all([read("a"), read("b")]);
    seen.push(a, b);
    print(seen.length);
    seen.push(await read("c"));
    return seen;
}
"#;

/// The waiting call's open host calls, by their first argument.
fn paths(i: &mut Instance, calls: &[CallId]) -> Vec<String> {
    calls
        .iter()
        .map(|id| {
            i.host_call(*id)
                .unwrap()
                .arg(0)
                .as_str()
                .unwrap()
                .into_owned()
        })
        .collect()
}

#[test]
fn a_waiting_call_continues_from_its_snapshot() {
    let mut first = image(PROGRAM).instantiate(Limits::default()).unwrap();
    first.start_export("program.ts", "main", &[]).unwrap();
    let Step::Wait(calls) = first.step().unwrap() else {
        panic!("the call waits on both reads");
    };
    assert_eq!(paths(&mut first, &calls), ["a", "b"]);
    let snapshot = first.snapshot("the host's data").unwrap();
    drop(first);

    // Another image of the same setup, as another process builds it.
    let resumed = image(PROGRAM).resume(Limits::default(), &snapshot).unwrap();
    assert_eq!(resumed.data, "the host's data");
    let mut i = resumed.instance;
    assert_eq!(paths(&mut i, &resumed.calls), ["a", "b"]);
    for (id, text) in resumed.calls.iter().zip(["A", "B"]) {
        i.resolve(*id, Ok(Value::Str(text))).unwrap();
    }
    let mut printed = Vec::new();
    let result = loop {
        match i.step().unwrap() {
            Step::Done => break i.result().unwrap().to_data().unwrap(),
            Step::Yield => {}
            Step::HostCall(id) => {
                let call = i.host_call(id).unwrap();
                assert_eq!(call.fn_id(), PRINT);
                printed.push(call.arg(0).to_data().unwrap());
                call.reply(Ok(Value::Undefined)).unwrap();
            }
            Step::Wait(calls) => {
                assert_eq!(paths(&mut i, &calls), ["c"]);
                i.resolve(calls[0], Ok(Value::Str("C"))).unwrap();
            }
        }
    };
    assert_eq!(printed, [Data::from(2)]);
    assert_eq!(
        result,
        Data::Array(vec!["A".into(), "B".into(), "C".into()])
    );
}

#[test]
fn only_a_waiting_call_has_a_snapshot() {
    let mut i = image(PROGRAM).instantiate(Limits::default()).unwrap();
    assert_eq!(
        i.snapshot(""),
        Err(Error::Snapshot("no call is waiting".into()))
    );
}
