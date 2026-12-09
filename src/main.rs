use std::path::PathBuf;
use std::process::ExitCode;

use agent_status_sync::hooks::run_hook_cli;
use agent_status_sync::reader::AgentStatusReader;

fn main() -> ExitCode {
    let args: Vec<String> = std::env::args().skip(1).collect();
    if args.first().map(String::as_str) == Some("--hook") {
        let code = run_hook_cli(&args[1..]);
        return ExitCode::from(code as u8);
    }

    let mut dump = false;
    let mut status_dir: Option<PathBuf> = None;
    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--dump" => dump = true,
            "--status-dir" => {
                i += 1;
                if i < args.len() {
                    status_dir = Some(PathBuf::from(&args[i]));
                }
            }
            "-h" | "--help" => {
                println!("Usage: agent-status-sync (--hook <state> | --dump [--status-dir PATH])");
                return ExitCode::SUCCESS;
            }
            other => {
                eprintln!("Unknown argument: {other}");
                return ExitCode::from(2);
            }
        }
        i += 1;
    }

    if dump {
        let mut reader = AgentStatusReader::new(status_dir.as_deref());
        let records = reader.read_records();
        println!("{}", serde_json::to_string_pretty(&records).unwrap_or_else(|_| "[]".into()));
        return ExitCode::SUCCESS;
    }

    println!("Usage: agent-status-sync (--hook <state> | --dump [--status-dir PATH])");
    ExitCode::SUCCESS
}
