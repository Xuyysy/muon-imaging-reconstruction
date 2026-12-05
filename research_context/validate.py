"""Read-only Git-backed context index validation. Standard library only."""
import json
import re
import subprocess
from pathlib import Path

STATE = "research_context/STATE.json"


def git(*args):
    return subprocess.check_output(["git", *args], text=True, stderr=subprocess.STDOUT).strip()


def require(condition, message):
    if not condition:
        raise ValueError(message)


def main():
    text = Path(STATE).read_text(encoding="utf-8")
    state = json.loads(text)
    require(state["schema_version"] == 1, "unsupported schema")
    require(type(state["revision"]) is int and state["revision"] > 0, "invalid revision")
    require(state["repository"] == "Xuyysy/muon-imaging-reconstruction", "wrong repository")
    require(state["context_branch"] == "research/context", "wrong context branch")
    refs = state["refs"]
    for key, value in refs.items():
        sha, branch = value["sha"], value["branch"]
        require(bool(re.fullmatch(r"[0-9a-f]{40}", sha)), f"{key}: full commit required")
        require(git("cat-file", "-t", sha) == "commit", f"{key}: not commit")
        git("check-ref-format", "refs/heads/" + branch)
        try:
            tip = git("rev-parse", "--verify", "refs/remotes/origin/" + branch)
        except subprocess.CalledProcessError:
            tip = None
        if tip != sha:
            print(f"DRIFT: {key}: {branch} tip {tip}, pinned {sha}; review before advancing")
    for section in ("evidence", "decisions", "tasks"):
        ids = [item["id"] for item in state[section]]
        require(len(ids) == len(set(ids)), f"{section}: duplicate IDs")
    tasks = {item["id"] for item in state["tasks"]}
    require(state["next_action"]["task"] in tasks, "unknown next task")
    require(state["science"]["checkpoint"] in refs, "unknown science ref")
    decisions = {item["id"] for item in state["decisions"]}
    for item in state["decisions"]:
        for key in ("supersedes", "superseded_by"):
            if key in item:
                require(item[key] in decisions and item[key] != item["id"], "invalid decision link")

    paths = set()
    def visit(obj):
        if isinstance(obj, dict):
            if "ref" in obj and "path" in obj:
                require(obj["ref"] in refs, f"unknown ref: {obj['ref']}")
                path = obj["path"]
                require(not path.startswith("/") and ".." not in Path(path).parts, "invalid evidence path")
                paths.add((refs[obj["ref"]]["sha"], path))
            elif "path" in obj and obj is not state:
                # Local context pointers have no ref.
                if obj is state.get("external_review") or obj is state["engineering"].get("context_validation"):
                    require(Path(obj["path"]).is_file(), f"missing context file: {obj['path']}")
            for value in obj.values():
                visit(value)
        elif isinstance(obj, list):
            for value in obj:
                visit(value)
    visit(state)
    for sha, path in sorted(paths):
        require(git("cat-file", "-t", sha + ":" + path) == "blob", f"missing evidence file: {path}")
    if git("rev-list", "--count", "HEAD") != "1":
        try:
            previous = json.loads(git("show", "HEAD^:" + STATE))
        except subprocess.CalledProcessError:
            previous = None
        if previous is not None:
            require(state["revision"] == previous["revision"] + int(state != previous), "revision does not match changed state")
    print(f"PASS: revision={state['revision']}, {len(refs)} immutable refs, {len(paths)} unique evidence paths")


if __name__ == "__main__":
    main()
