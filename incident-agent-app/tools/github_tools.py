from urllib.parse import urlparse
from databricks.sdk import WorkspaceClient
from github import Auth, Github
from langchain_core.tools import tool



# ------------------------------------------
# GitHub authentication
# ------------------------------------------

def get_github_client():

    w = WorkspaceClient()

    app_id = w.dbutils.secrets.get(
        scope="github_details",
        key="username"
    )

    private_key = w.dbutils.secrets.get(
        scope="github_details",
        key="password"
    )

    installation_id = w.dbutils.secrets.get(
        scope="github_details",
        key="installation_id"
    )

    app_auth = Auth.AppAuth(
        app_id=int(app_id),
        private_key=private_key
    )

    installation_auth = app_auth.get_installation_auth(
        installation_id=int(installation_id)
    )

    return Github(auth=installation_auth)


# ------------------------------------------
# Resolve repository
# ------------------------------------------

def get_repository(git_url: str):

    parsed = urlparse(git_url)

    if (
        parsed.scheme != "https"
        or parsed.hostname != "github.com"
    ):
        raise ValueError(
            "Expected an HTTPS github.com repository URL"
        )

    path = parsed.path.strip("/").removesuffix(".git")

    parts = path.split("/")

    if len(parts) != 2 or not all(parts):
        raise ValueError(
            "Invalid repository URL. Expected owner/repository."
        )

    repo_name = "/".join(parts)

    github = get_github_client()

    return github.get_repo(repo_name)


# ------------------------------------------
# Tool 1: List repository files
# ------------------------------------------

@tool
def list_github_files(
    git_url: str,
    branch: str
) -> dict:
    """
    List source files in a GitHub repository at the
    specified branch.

    Use this tool to discover files before reading
    or searching source code.
    """

    repo = get_repository(git_url)

    tree = repo.get_git_tree(
        sha=branch,
        recursive=True
    )

    allowed_extensions = (
        ".py",
        ".sql",
        ".scala",
        ".json",
        ".yaml",
        ".yml",
        ".toml"
    )

    files = []

    for item in tree.tree:

        if item.type != "blob":
            continue

        if item.path.endswith(allowed_extensions):
            files.append(item.path)

    files.sort()

    return {
        "repository": repo.full_name,
        "branch": branch,
        "files": files[:500],
        "total_returned": min(len(files), 500),
        "truncated": (
            bool(tree.truncated)
            or len(files) > 500
        )
    }


# ------------------------------------------
# Tool 2: Read source file
# ------------------------------------------

@tool
def read_github_file(
    git_url: str,
    branch: str,
    file_path: str
) -> dict:
    """
    Read a specific source file from a GitHub
    repository at the provided branch.

    Use this tool to inspect code related to
    a Databricks job failure.
    """

    repo = get_repository(git_url)

    path = file_path.strip("/")

    if not path or ".." in path.split("/"):
        raise ValueError("Invalid file path")

    file = repo.get_contents(
        path=path,
        ref=branch
    )

    if isinstance(file, list):
        return {
            "error": "The provided path is a directory.",
            "file_path": path
        }

    if file.size > 200_000:
        return {
            "error": "File exceeds the 200 KB analysis limit.",
            "file_path": path
        }

    content = file.decoded_content.decode(
        "utf-8",
        errors="replace"
    )

    return {
        "repository": repo.full_name,
        "branch": branch,
        "file_path": file.path,
        "content": content
    }


# ------------------------------------------
# Tool 3: Search source files
# ------------------------------------------

@tool
def search_github_files(
    git_url: str,
    branch: str,
    search_text: str
) -> dict:
    """
    Search source files in a GitHub repository
    at the specified branch.

    Returns matching file paths, line numbers,
    and matching source lines.

    Use this tool to locate functions, variables,
    imports, and related code.
    """

    repo = get_repository(git_url)

    tree = repo.get_git_tree(
        sha=branch,
        recursive=True
    )

    allowed_extensions = (
        ".py",
        ".sql",
        ".scala",
        ".json",
        ".yaml",
        ".yml",
        ".toml"
    )

    matches = []
    scanned = 0
    eligible = 0
    skipped = 0

    for item in sorted(tree.tree, key=lambda x: x.path):

        if item.type != "blob":
            continue

        if not item.path.endswith(allowed_extensions):
            continue

        eligible += 1

        if scanned >= 100:
            break

        if item.size is not None and item.size > 100_000:
            skipped += 1
            continue

        try:
            file = repo.get_contents(
                path=item.path,
                ref=branch
            )

            content = file.decoded_content.decode(
                "utf-8",
                errors="replace"
            )

            scanned += 1

            for line_number, line in enumerate(
                content.splitlines(),
                start=1
            ):

                if search_text.lower() in line.lower():

                    matches.append({
                        "file_path": item.path,
                        "line_number": line_number,
                        "code": line.strip()[:500]
                    })

                    if len(matches) >= 20:
                        return {
                            "repository": repo.full_name,
                            "branch": branch,
                            "matches": matches,
                            "scanned_files": scanned,
                            "truncated": True
                        }

        except Exception:
            skipped += 1
            continue

    return {
        "repository": repo.full_name,
        "branch": branch,
        "matches": matches,
        "scanned_files": scanned,
        "skipped_files": skipped,
        "truncated": (
            bool(tree.truncated)
            or scanned + skipped < eligible
        )
    }

from langchain_core.tools import tool


@tool
def get_recent_commits(
    git_url: str,
    branch: str,
    file_path: str = "",
    limit: int = 10
) -> dict:
    """
    Retrieve recent commits from a GitHub repository.

    Use this tool to investigate changes that may have
    contributed to a Databricks job failure.

    Args:
        git_url: GitHub repository URL.
        branch: Branch name or exact commit SHA.
        file_path: Optional file path to filter commits.
        limit: Maximum commits to return, between 1 and 20.

    Returns:
        Repository, branch, file path, and commit details.
    """

    repo = get_repository(git_url)

    if not branch or not branch.strip():
        raise ValueError("Branch or commit SHA is required.")

    limit = max(1, min(int(limit), 20))

    file_path = file_path.strip().lstrip("/")

    if ".." in file_path.split("/"):
        raise ValueError("Invalid file path.")

    # Restrict commit history to the supplied branch/ref.
    if file_path:
        commits = repo.get_commits(
            sha=branch,
            path=file_path
        )
    else:
        commits = repo.get_commits(
            sha=branch
        )

    results = []

    for commit in commits[:limit]:

        commit_info = commit.commit

        author = commit_info.author
        committer = commit_info.committer

        results.append({
            "sha": commit.sha,

            "message": commit_info.message,

            "author": (
                author.name
                if author else None
            ),

            "author_date": (
                author.date.isoformat()
                if author and author.date
                else None
            ),

            "committer_date": (
                committer.date.isoformat()
                if committer and committer.date
                else None
            ),

            "commit_url": commit.html_url
        })

    return {
        "repository": repo.full_name,
        "branch": branch,
        "file_path": file_path or None,
        "commits": results,
        "returned_count": len(results),
        "limit": limit
    }

@tool
def get_commit_details(
    git_url: str,
    commit_sha: str,
    file_path: str = "",
    max_files: int = 20
) -> dict:
    """
    Retrieve details and code changes for a GitHub commit.

    Use this tool to investigate whether a particular
    commit introduced or modified code related to a
    Databricks job failure.

    Args:
        git_url: GitHub repository URL.
        commit_sha: Exact commit SHA to inspect.
        file_path: Optional file path to filter changed files.
        max_files: Maximum changed files to return.

    Returns:
        Commit metadata, changed files, and code patches.
    """

    repo = get_repository(git_url)

    if not commit_sha or not commit_sha.strip():
        raise ValueError("Commit SHA is required.")

    max_files = max(1, min(int(max_files), 50))

    file_path = file_path.strip().lstrip("/")

    if ".." in file_path.split("/"):
        raise ValueError("Invalid file path.")

    commit = repo.get_commit(commit_sha)

    changed_files = []

    matching_files = 0
    inspected_files = 0
    truncated = False

    for file in commit.files:

        inspected_files += 1

        # Filter to a specific file when provided.
        if file_path and file.filename != file_path:
            continue

        matching_files += 1

        if len(changed_files) >= max_files:
            truncated = True
            break

        patch = file.patch or ""

        # Limit the amount of diff sent to Claude.
        patch_limit = 6000

        changed_files.append({
            "filename": file.filename,
            "status": file.status,
            "additions": file.additions,
            "deletions": file.deletions,
            "changes": file.changes,
            "patch": patch[:patch_limit],
            "patch_truncated": len(patch) > patch_limit,
            "patch_available": bool(patch)
        })

    return {
        "repository": repo.full_name,

        "commit_sha": commit.sha,

        "commit_message": commit.commit.message,

        "commit_url": commit.html_url,

        "author": (
            commit.commit.author.name
            if commit.commit.author
            else None
        ),

        "commit_date": (
            commit.commit.committer.date.isoformat()
            if commit.commit.committer
            and commit.commit.committer.date
            else None
        ),

        "statistics": {
            "additions": commit.stats.additions,
            "deletions": commit.stats.deletions,
            "total_changes": commit.stats.total
        },

        "file_path_filter": file_path or None,

        "changed_files": changed_files,

        "returned_files": len(changed_files),

        "inspected_files": inspected_files,

        "matching_files_seen": matching_files,

        "truncated": truncated
    }