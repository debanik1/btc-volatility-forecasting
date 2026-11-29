# Publish the prepared repository

The package is a repository draft. It has not been uploaded to GitHub by preparing or downloading it. No open-source license has been selected yet; choose one before licensing the code for reuse. The draft can be published privately for review.

## Windows PowerShell

Extract the ZIP into a folder and open PowerShell in that repository directory. Install [Git for Windows](https://git-scm.com/downloads/win) and [GitHub CLI](https://cli.github.com/) if they are not already installed, then reopen PowerShell.

```powershell
powershell.exe -NoProfile -ExecutionPolicy Bypass -File .\scripts\Publish-Repository.ps1
```

This creates **`btc-volatility-forecasting` as a private repository** under the GitHub account you sign in to. For a public portfolio repository, explicitly choose:

```powershell
powershell.exe -NoProfile -ExecutionPolicy Bypass -File .\scripts\Publish-Repository.ps1 -Visibility public
```

The script verifies the release's SHA256 file list, copies only those files into a new separate checkout beside the extracted package, creates a local commit and runs `gh repo create ... --push`. It retains that checkout and prints its location. It does not add raw data, logs or any unrelated files found beside the extracted package. It refuses to overwrite an existing repository. If repository creation succeeds but pushing fails, inspect the printed repository URL and retained checkout before retrying.

Use `-Name another-name` to choose a different unused repository name. The publisher uses GitHub's noreply email format for its local initial commit; it does not change your global Git author identity. It configures GitHub CLI's Git credential helper after successful authentication.

GitHub CLI may ask you to authorize access in your browser, including permission to upload the repository's checks workflow. If you authenticate using a manually supplied token, it must have the required repository and workflow permissions; that token is never requested or embedded in this package.

The checked file list is intentionally strict. If you edit the draft before publishing, regenerate and review the release manifest or commit your reviewed changes using your normal Git workflow. The publisher will not silently upload changed files.

## Browser alternative

Create a new empty repository at [github.com/new](https://github.com/new), choose its visibility and upload the package's source files. Do not upload the ZIP as the sole repository file: GitHub should display the README and code directly. Include `.github/`, `.gitignore` and `.gitattributes` when using your Git client. Raw archives and generated scientific output trees stay external.

## Before selecting public visibility

Review the README, interpretation limits, source code and reported-result provenance. The key outstanding evidence item is the original full forecast/manifest/environment export: the current result tables are author-reported console transcriptions. A new historical rerun has not been completed for this draft. Hosted CI will only acquire a result after the workflow actually runs on GitHub.
