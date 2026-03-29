#!/usr/bin/env python3
"""Parse Claude Code JSONL session logs and output recent session summaries.

Finds sessions matching the given working directory (including subdirectories),
selects the most recent ones (max of last 2 days or last 2 sessions), and
outputs a structured summary of user messages, assistant responses, tool usage,
and files touched. Uses tiktoken for approximate token counting and caps output
at a configurable token limit (default 40k).
"""

import argparse
import glob
import json
import os
import sys
from collections import deque
from datetime import datetime, timedelta, timezone

import tiktoken


CLAUDE_PROJECTS_DIR = os.path.expanduser("~/.claude/projects")
ENCODER = tiktoken.get_encoding("cl100k_base")

# Commands to filter from "Key Commands" output (exact first token match)
TRIVIAL_COMMANDS = {"ls", "echo", "cat", "head", "tail"}

# Max characters per message in rendered output
MAX_MSG_CHARS = 2000

# Role labels used in rendering (for token estimation)
ROLE_LABELS = {"user": "User", "assistant": "Claude", "subagent-user": "Subagent-User", "subagent-assistant": "Subagent-Claude"}


def count_tokens(text):
    return len(ENCODER.encode(text))


def truncate_msg_text(text):
    """Truncate message text the same way rendering does."""
    if len(text) > MAX_MSG_CHARS:
        return text[:MAX_MSG_CHARS] + "... [truncated]"
    return text


def estimate_msg_tokens(msg):
    """Estimate tokens for a single message as it would be rendered.

    Matches the format in format_session_for_output: **Role:** text\\n\\n
    """
    role = ROLE_LABELS.get(msg["role"], msg["role"])
    rendered = f"**{role}:** {truncate_msg_text(msg['text'])}\n\n"
    return count_tokens(rendered)


def parse_timestamp(timestamp_str):
    """Parse a timestamp string into a timezone-aware datetime, or None."""
    if not timestamp_str:
        return None
    try:
        ts = datetime.fromisoformat(timestamp_str.replace("Z", "+00:00"))
        if ts.tzinfo is None:
            ts = ts.replace(tzinfo=timezone.utc)
        return ts
    except (ValueError, TypeError):
        return None


def cwd_to_project_dir_prefix(cwd):
    """Convert a working directory path to the Claude project directory name prefix."""
    return cwd.replace("/", "-").replace("_", "-")


def verify_project_dir_matches_cwd(project_dir_name, cwd):
    """Verify a project directory actually corresponds to the given cwd or a subdirectory.

    Since both / and _ map to -, there can be false positives
    (e.g., /foo/bar_baz and /foo/bar/baz both become -foo-bar-baz).
    We verify by reading the cwd from the first session file.
    """
    jsonl_files = sorted(glob.glob(os.path.join(CLAUDE_PROJECTS_DIR, project_dir_name, "*.jsonl")))
    if not jsonl_files:
        return True  # No files to check; keep it (it won't produce sessions anyway)
    with open(jsonl_files[0]) as f:
        for line in f:
            try:
                entry = json.loads(line)
            except json.JSONDecodeError:
                continue
            if entry.get("cwd"):
                session_cwd = entry["cwd"]
                return session_cwd == cwd or session_cwd.startswith(cwd + "/")
    return True  # No cwd found; keep it


def find_matching_project_dirs(cwd):
    """Find all project directories that match the cwd or its subdirectories."""
    prefix = cwd_to_project_dir_prefix(cwd)
    results = []
    if not os.path.isdir(CLAUDE_PROJECTS_DIR):
        return results
    for entry in os.listdir(CLAUDE_PROJECTS_DIR):
        full = os.path.join(CLAUDE_PROJECTS_DIR, entry)
        if os.path.isdir(full) and (entry == prefix or entry.startswith(prefix + "-")):
            if verify_project_dir_matches_cwd(entry, cwd):
                results.append(full)
    return sorted(results)


def find_main_session_files(project_dirs):
    """Find .jsonl files directly in project dirs (subagents are in subdirectories)."""
    files = []
    for d in project_dirs:
        files.extend(glob.glob(os.path.join(d, "*.jsonl")))
    return files


def find_subagent_files_for_session(project_dirs, session_uuid):
    """Find subagent .jsonl files for a given parent session UUID."""
    files = []
    for d in project_dirs:
        files.extend(glob.glob(os.path.join(d, session_uuid, "subagents", "*.jsonl")))
    return sorted(files)


def parse_session(filepath):
    """Parse a single JSONL session file and extract key information.

    Tracks min/max timestamps (not first/last in file order) for correct
    session selection even if JSONL lines are not strictly chronological.
    """
    messages = []
    cwd = None
    min_timestamp = None
    max_timestamp = None
    tools_used = {}
    files_edited = set()
    files_written = set()
    bash_commands = []

    try:
        f = open(filepath, errors="replace")
    except OSError:
        return _make_session(filepath)

    with f:
        for line in f:
            try:
                entry = json.loads(line)
            except json.JSONDecodeError:
                continue

            entry_type = entry.get("type")
            ts = parse_timestamp(entry.get("timestamp"))
            if ts:
                if min_timestamp is None or ts < min_timestamp:
                    min_timestamp = ts
                if max_timestamp is None or ts > max_timestamp:
                    max_timestamp = ts

            if entry.get("cwd") and not cwd:
                cwd = entry["cwd"]

            if entry_type == "user":
                msg = entry.get("message", {})
                content = msg.get("content", "")
                if isinstance(content, str) and content.strip():
                    messages.append({"role": "user", "text": content.strip(), "timestamp": ts})
                elif isinstance(content, list):
                    for block in content:
                        if isinstance(block, dict) and block.get("type") == "text":
                            text = block.get("text", "").strip()
                            if text:
                                messages.append({"role": "user", "text": text, "timestamp": ts})

            elif entry_type == "assistant":
                msg_content = entry.get("message", {}).get("content", [])
                if not isinstance(msg_content, list):
                    continue
                for block in msg_content:
                    if not isinstance(block, dict):
                        continue
                    if block.get("type") == "text":
                        text = block.get("text", "").strip()
                        if text:
                            messages.append({"role": "assistant", "text": text, "timestamp": ts})
                    elif block.get("type") == "tool_use":
                        tool_name = block.get("name", "unknown")
                        tools_used[tool_name] = tools_used.get(tool_name, 0) + 1
                        tool_input = block.get("input", {})
                        if not isinstance(tool_input, dict):
                            continue
                        if tool_name == "Edit":
                            fp = tool_input.get("file_path", "")
                            if fp:
                                files_edited.add(fp)
                        elif tool_name == "Write":
                            fp = tool_input.get("file_path", "")
                            if fp:
                                files_written.add(fp)
                        elif tool_name == "Bash":
                            cmd = tool_input.get("command", "")
                            if cmd:
                                bash_commands.append(cmd)

    result = _make_session(filepath)
    result.update({
        "cwd": cwd,
        "first_timestamp": min_timestamp,
        "last_timestamp": max_timestamp,
        "messages": messages,
        "tools_used": tools_used,
        "files_edited": sorted(files_edited),
        "files_written": sorted(files_written),
        "bash_commands": bash_commands,
    })
    return result


def _make_session(filepath):
    """Return a session dict with default empty values."""
    return {
        "filepath": filepath,
        "session_uuid": os.path.splitext(os.path.basename(filepath))[0],
        "cwd": None,
        "first_timestamp": None,
        "last_timestamp": None,
        "messages": [],
        "tools_used": {},
        "files_edited": [],
        "files_written": [],
        "bash_commands": [],
    }


def merge_subagent_into_session(session, subagent):
    """Merge subagent messages into parent session in-place.

    Modifies the parent session's messages, tools, files, commands, and timestamps.
    Subagent messages are shallow-copied so the subagent dict is not mutated.
    """
    tagged_messages = [
        {**msg, "role": f"subagent-{msg['role']}"}
        for msg in subagent["messages"]
    ]

    all_messages = session["messages"] + tagged_messages
    all_messages.sort(key=lambda m: m.get("timestamp") or datetime.min.replace(tzinfo=timezone.utc))
    session["messages"] = all_messages

    for tool, count in subagent["tools_used"].items():
        session["tools_used"][tool] = session["tools_used"].get(tool, 0) + count

    # Update parent timestamps to reflect subagent time range
    for ts_key in ("first_timestamp", "last_timestamp"):
        sub_ts = subagent[ts_key]
        if sub_ts:
            parent_ts = session[ts_key]
            if parent_ts is None:
                session[ts_key] = sub_ts
            elif ts_key == "first_timestamp":
                session[ts_key] = min(parent_ts, sub_ts)
            else:
                session[ts_key] = max(parent_ts, sub_ts)

    session["files_edited"] = sorted(set(session["files_edited"]) | set(subagent["files_edited"]))
    session["files_written"] = sorted(set(session["files_written"]) | set(subagent["files_written"]))
    session["bash_commands"].extend(subagent["bash_commands"])


def select_sessions(sessions, days=2, min_sessions=2):
    """Select sessions: max(last N days, last M sessions).

    Uses last_timestamp for recency (so multi-day sessions that were active
    within the window are included).
    """
    if not sessions:
        return []

    # Sort by most recent activity (last_timestamp), falling back to first_timestamp
    def sort_key(s):
        return s["last_timestamp"] or s["first_timestamp"] or datetime.min.replace(tzinfo=timezone.utc)

    sessions = sorted(sessions, key=sort_key, reverse=True)

    cutoff = datetime.now(timezone.utc) - timedelta(days=days)
    # Include sessions with any activity within the window
    by_time = [s for s in sessions if sort_key(s) >= cutoff]
    by_count = sessions[:min_sessions]

    selected_ids = set()
    result = []
    for s in by_time + by_count:
        sid = s["filepath"]
        if sid not in selected_ids:
            selected_ids.add(sid)
            result.append(s)

    result.sort(key=lambda s: s["first_timestamp"] or datetime.min.replace(tzinfo=timezone.utc))
    return result


def format_session_for_output(session, session_num):
    """Format a single session's data for Claude to summarize."""
    lines = []
    ts = session["first_timestamp"]
    ts_str = ts.strftime("%Y-%m-%d %H:%M UTC") if ts else "unknown time"
    duration = ""
    if session["first_timestamp"] and session["last_timestamp"]:
        delta = session["last_timestamp"] - session["first_timestamp"]
        mins = int(delta.total_seconds() / 60)
        if mins > 0:
            duration = f" ({mins} min)"

    lines.append(f"## Session {session_num}: {ts_str}{duration}")
    if session["cwd"]:
        lines.append(f"Working directory: {session['cwd']}")
    lines.append("")

    # Conversation
    if not session["messages"]:
        lines.append("*[No conversation messages]*")
        lines.append("")
    else:
        lines.append("### Conversation")
        for msg in session["messages"]:
            role = ROLE_LABELS.get(msg["role"], msg["role"])
            lines.append(f"**{role}:** {truncate_msg_text(msg['text'])}")
            lines.append("")

    # Files touched (deduplicate: if a file was both written and edited, show as edited)
    edited = set(session["files_edited"])
    written_only = sorted(set(session["files_written"]) - edited)
    if edited or written_only:
        lines.append("### Files Modified")
        for f in sorted(edited):
            lines.append(f"- edited: {f}")
        for f in written_only:
            lines.append(f"- written: {f}")
        lines.append("")

    # Tool usage summary
    if session["tools_used"]:
        lines.append("### Tool Usage")
        for tool, count in sorted(session["tools_used"].items(), key=lambda x: -x[1]):
            lines.append(f"- {tool}: {count}x")
        lines.append("")

    # Key bash commands (filter by first token to avoid catching lsof, lsblk, etc.)
    interesting_cmds = []
    for c in session["bash_commands"]:
        tokens = c.split()
        first_token = tokens[0] if tokens else c
        if first_token not in TRIVIAL_COMMANDS:
            interesting_cmds.append(c)
    if interesting_cmds:
        lines.append("### Key Commands")
        shown = 0
        for cmd in interesting_cmds:
            if shown >= 30:
                lines.append(f"... ({len(interesting_cmds) - shown} more)")
                break
            if len(cmd) > 300:
                cmd = cmd[:300] + "..."
            lines.append(f"```\n{cmd}\n```")
            shown += 1
        lines.append("")

    return "\n".join(lines)


def trim_sessions_to_budget(sessions, max_tokens):
    """Trim sessions to fit within token budget.

    First removes oldest messages using deque for O(1) popleft. If still over
    budget after all messages are removed, drops entire sessions (oldest first).

    Returns (sessions, rendered_output) to avoid redundant re-rendering.
    """
    output = render_all_sessions(sessions)
    total_tokens = count_tokens(output)
    if total_tokens <= max_tokens:
        return sessions, output

    excess = total_tokens - max_tokens

    # Convert message lists to deques for O(1) left removal
    for session in sessions:
        session["messages"] = deque(session["messages"])

    # Remove messages from oldest sessions first
    removed_tokens = 0
    for session in sessions:
        while session["messages"] and removed_tokens < excess:
            msg = session["messages"].popleft()
            removed_tokens += estimate_msg_tokens(msg)

    # Convert back to lists
    for session in sessions:
        session["messages"] = list(session["messages"])

    # Verify and fix any remaining overshoot by tracking token count directly
    # (only re-render when dropping an entire session, since non-message content changes)
    output = render_all_sessions(sessions)
    total_tokens = count_tokens(output)

    trimmed = False
    while total_tokens > max_tokens:
        # Try removing a message first (subtract estimated tokens without re-rendering)
        trimmed = False
        for session in sessions:
            if session["messages"]:
                msg = session["messages"].pop(0)
                total_tokens -= estimate_msg_tokens(msg)
                trimmed = True
                break

        # If no messages left anywhere, drop the oldest session entirely
        # and re-render since non-message content (headers, files, tools) changes
        if not trimmed:
            if sessions:
                dropped = sessions.pop(0)
                print(f"Dropped entire session to fit budget: {dropped['session_uuid'][:8]}...", file=sys.stderr)
                output = render_all_sessions(sessions)
                total_tokens = count_tokens(output)
            else:
                break

    # Final render if messages were removed (token subtraction was approximate)
    if trimmed:
        output = render_all_sessions(sessions)

    return sessions, output


def render_all_sessions(sessions):
    """Render all sessions to a single string."""
    parts = []
    for i, session in enumerate(sessions, 1):
        parts.append(format_session_for_output(session, i))
        parts.append("---\n")
    return "\n".join(parts)


class DateTimeEncoder(json.JSONEncoder):
    """JSON encoder that handles datetime objects."""
    def default(self, obj):
        if isinstance(obj, datetime):
            return obj.isoformat()
        return super().default(obj)


def main():
    parser = argparse.ArgumentParser(description="Parse Claude Code session logs for recall/review")
    parser.add_argument("--cwd", default=os.getcwd(), help="Working directory to match sessions for")
    parser.add_argument("--days", type=int, default=2, help="Look back N days (default: 2)")
    parser.add_argument("--min-sessions", type=int, default=2,
                        help="Minimum sessions to include (default: 2). Sessions are selected first, then trimmed to fit --max-tokens")
    parser.add_argument("--max-tokens", type=int, default=40000,
                        help="Max output tokens (default: 40000). Applied after session selection; oldest messages are trimmed first")
    parser.add_argument("--json", action="store_true", help="Output raw JSON instead of formatted text")
    parser.add_argument("--include-current", action="store_true", help="Include the current (most recent) session in output")
    args = parser.parse_args()

    cwd = os.path.abspath(args.cwd)
    print(f"Searching for sessions matching: {cwd}", file=sys.stderr)

    project_dirs = find_matching_project_dirs(cwd)
    if not project_dirs:
        print(f"No project directories found for {cwd}", file=sys.stderr)
        print("No recent sessions found.")
        return

    print(f"Found {len(project_dirs)} matching project dir(s)", file=sys.stderr)

    session_files = find_main_session_files(project_dirs)
    if not session_files:
        print("No session files found.", file=sys.stderr)
        print("No recent sessions found.")
        return

    print(f"Found {len(session_files)} session file(s), parsing...", file=sys.stderr)

    sessions = []
    for sf in session_files:
        parsed = parse_session(sf)
        if parsed["messages"]:
            sessions.append(parsed)

    # Exclude the most recent session (the active one) based on last_timestamp
    # inside the JSONL content, not filesystem mtime (which can be changed by
    # syncthing or other tools)
    if not args.include_current and sessions:
        most_recent = max(sessions, key=lambda s: s["last_timestamp"] or datetime.min.replace(tzinfo=timezone.utc))
        sessions.remove(most_recent)
        print(f"Excluding current session: {most_recent['session_uuid'][:8]}...", file=sys.stderr)

    selected = select_sessions(sessions, days=args.days, min_sessions=args.min_sessions)

    if not selected:
        print("No recent sessions found.")
        return

    print(f"Selected {len(selected)} main session(s)", file=sys.stderr)

    # Estimate token usage of main sessions (sum per-message estimates + overhead)
    tokens_used = sum(estimate_msg_tokens(m) for s in selected for m in s["messages"])
    print(f"Main sessions: ~{tokens_used} tokens", file=sys.stderr)

    # If under budget, try adding subagent logs
    if tokens_used < args.max_tokens:
        remaining = args.max_tokens - tokens_used
        print(f"Budget remaining: {remaining} tokens, looking for subagent logs...", file=sys.stderr)

        for session in selected:
            subagent_files = find_subagent_files_for_session(project_dirs, session["session_uuid"])
            if not subagent_files:
                continue
            print(f"  Found {len(subagent_files)} subagent file(s) for session {session['session_uuid'][:8]}...", file=sys.stderr)
            for saf in subagent_files:
                sub_parsed = parse_session(saf)
                if not sub_parsed["messages"]:
                    continue
                # Estimate tokens using same per-message rendering estimate as trimming
                sub_tokens = sum(estimate_msg_tokens(m) for m in sub_parsed["messages"])
                if sub_tokens <= remaining:
                    merge_subagent_into_session(session, sub_parsed)
                    remaining -= sub_tokens
                    print(f"    Merged subagent ({sub_tokens} tokens), {remaining} remaining", file=sys.stderr)
                else:
                    print(f"    Skipping subagent ({sub_tokens} tokens exceeds {remaining} remaining)", file=sys.stderr)

    # Trim to fit budget (returns sessions and the final rendered output)
    selected, output = trim_sessions_to_budget(selected, args.max_tokens)

    print(f"Final output: {count_tokens(output)} tokens", file=sys.stderr)

    if args.json:
        print(json.dumps(selected, indent=2, cls=DateTimeEncoder))
    else:
        print(f"# Recent Sessions for {cwd}\n")
        print(output)


if __name__ == "__main__":
    main()
