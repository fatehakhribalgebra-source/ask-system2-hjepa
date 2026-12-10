# Save the local H-JEPA changes into hjepa_changes/ (the layout RESTORE.md applies):
#   hjepa_changes/hjepa_modified_files.patch  = changes to files that exist upstream at BASE_COMMIT
#   hjepa_changes/new_files/...               = files that do not exist upstream
# Run from the repo root:  powershell -File tools/save_hjepa_changes.ps1
$ErrorActionPreference = "Stop"
$repo = Split-Path -Parent $PSScriptRoot
$base = (Get-Content "$repo\hjepa_changes\BASE_COMMIT.txt" -Raw).Trim()
Push-Location "$repo\H-JEPA"
try {
    git add -A | Out-Null
    git diff --cached --diff-filter=M "--output=$repo\hjepa_changes\hjepa_modified_files.patch" $base
    $new = git diff --cached --name-only --diff-filter=A $base
    foreach ($f in $new) {
        $dst = Join-Path "$repo\hjepa_changes\new_files" $f
        New-Item -ItemType Directory -Force (Split-Path -Parent $dst) | Out-Null
        Copy-Item -Force $f $dst
    }
    git reset -q | Out-Null
    "patch: $((git diff --cached --diff-filter=M --name-only $base | Measure-Object).Count) files; new files: $(@($new).Count)"
} finally { Pop-Location }
