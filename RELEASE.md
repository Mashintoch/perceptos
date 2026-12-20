# Releasing perceptos 1.0.0

Do the steps in order. Commands are PowerShell from the repository root unless noted.
Part A can be done any time before launch; part B is launch day. Nothing in this repository
publishes on its own: uploads happen only when you push a `v*` or `horasis-v*` tag and approve
the `pypi` environment.

## A. Before launch day

### A1. Free the `v1.0.0` tag

The horasis 1.0.0 and 1.0.1 releases used the tags `v1.0.0` and `v1.0.1`, so a perceptos
`v1.0.0` tag push is rejected until they move. Re-tag them as `horasis-v1.0.x`:

```powershell
git fetch origin --tags
git tag -a horasis-v1.0.0 v1.0.0^{} -m "horasis 1.0.0"
git tag -a horasis-v1.0.1 v1.0.1^{} -m "horasis 1.0.1"
git push origin horasis-v1.0.0 horasis-v1.0.1
```

If GitHub releases exist for `v1.0.0`/`v1.0.1`, edit each to use its new `horasis-v…` tag
first. Then delete the old tags:

```powershell
git push origin :refs/tags/v1.0.0 :refs/tags/v1.0.1
git tag -d v1.0.0 v1.0.1
```

(The publish workflow ignores `horasis-v1.0.x` tags: `publish-horasis.yml` checks the tag
against the shim's version, 2.0.0, and stops.)

### A2. Rename the GitHub repository

Settings → General → Repository name: `horasis` → `perceptos`. GitHub redirects the old URL.
Then locally:

```powershell
git remote set-url origin https://github.com/Mashintoch/perceptos.git
```

Never create a new repository called `horasis` under Mashintoch afterwards: that breaks the
redirect.

### A3. Host the model exports

Three default models are ONNX exports this project builds: `rfdetr-nano`, `rfdetr-seg-nano`
and `marqo-nsfw-384`. The engine downloads them from a **public Cloudflare R2 bucket on
`https://perceptos-models.mashintoch.com`** (`EXPORTS_BASE_URL` in
`src/perceptos/models/spec.py`), laid out by model id and SHA-256 so a URL never changes
meaning and a new export never overwrites an old one:

```
https://perceptos-models.mashintoch.com/<model id>/<sha256>/model.onnx
https://perceptos-models.mashintoch.com/<model id>/<sha256>/NOTICE.txt    source, licence, "converted by PerceptOS"
https://perceptos-models.mashintoch.com/<model id>/<sha256>/LICENSE.txt   Apache-2.0 text (required to redistribute)
```

This is the same layout as PerceptOS Cloud's private mirror bucket (`perceptos-models`), but a
**separate, public bucket** holding only these files: keep the Cloud mirror private.
`perceptos-models.mashintoch.com` is one level under `mashintoch.com` on purpose: Cloudflare's
free certificate covers `*.mashintoch.com` only one level deep.

1. Build the exports if `scripts\export\out\` doesn't have them (see `scripts/export/README.md`).
2. Create the bucket and its domain (needs `npx wrangler login` once):

   ```powershell
   npx wrangler r2 bucket create perceptos-public-models
   ```

   Cloudflare → R2 → `perceptos-public-models` → Settings → Custom Domains → Connect domain →
   `perceptos-models.mashintoch.com`. Leave the `r2.dev` URL disabled: Cloudflare rate-limits
   it and says it isn't for production.
3. Stage the files. This checks every file against its pin in `src/perceptos/models/spec.py`:

   ```powershell
   $Staging = "$env:TEMP\perceptos-staging"
   python scripts\export\stage_upload.py $Staging
   ```

4. Upload them (9 files):

   ```powershell
   Get-ChildItem -Recurse -File $Staging | ForEach-Object {
     $key  = $_.FullName.Substring($Staging.Length + 1).Replace('\', '/')
     $type = if ($_.Extension -eq '.onnx') { 'application/octet-stream' } else { 'text/plain; charset=utf-8' }
     npx wrangler r2 object put "perceptos-public-models/$key" --file "$($_.FullName)" `
       --content-type $type --cache-control "public, max-age=31536000, immutable" --remote
   }
   ```

5. Check every model URL in the registry (about 3 GB, streamed, nothing saved):

   ```powershell
   python scripts\check_model_urls.py
   ```

   It must end with `0 failure(s)`; `rfdetr-small` reports `skip (never built)`, which is
   expected. Until the upload is done, `perceptos models pull` fails for these three models and
   the publish workflow refuses to upload anything.

### A4. PyPI and TestPyPI

1. Accounts on https://pypi.org and https://test.pypi.org, 2FA on both.
2. On each site, add a **pending** trusted publisher (Account → Publishing):

   | Field | pypi.org | test.pypi.org |
   |---|---|---|
   | Project name | `perceptos` | `perceptos` |
   | Owner | `Mashintoch` | `Mashintoch` |
   | Repository | `perceptos` (the name after A2) | `perceptos` |
   | Workflow | `publish.yml` | `publish.yml` |
   | Environment | `pypi` | `testpypi` |

3. On pypi.org, project `horasis` → Settings → Publishing: add a trusted publisher with owner
   `Mashintoch`, repository `perceptos`, workflow `publish-horasis.yml`, environment `pypi`.
   Remove the old publisher that names the `horasis` repository.
4. In GitHub → Settings → Environments, create `pypi` (add yourself as a required reviewer,
   and limit deployments to tags matching `v*` and `horasis-v*`) and `testpypi`.

### A5. Publish the source without the development history

The development branches contain internal planning history that must not be pushed. Publish
the release tree as **one new commit on top of the public `main`**: the public history is
kept, nothing is force-pushed, and none of the development commits (or their messages) go out.

```powershell
git fetch origin
git switch release/1.0
git status                                      # must be clean

# Nothing private in the tree (this must print nothing):
git ls-tree -r --name-only release/1.0 | Select-String -Pattern 'PLAN|NOTES|\.env|\.onnx$|\.pt$|local-pins'

$tree = git rev-parse "release/1.0^{tree}"
$commit = git -c user.name="Paul Chibueze" -c user.email="94766465+chibuezedev@users.noreply.github.com" `
  commit-tree $tree -p origin/main -m "perceptos 1.0.0: the PerceptOS Engine (formerly horasis)"
git branch launch $commit

git log --oneline origin/main..launch           # exactly one commit
git diff --stat origin/main launch              # the whole change, for a last read
git diff release/1.0 launch                     # must print nothing: same tree
git push origin launch                          # then open a PR launch -> main
```

Wait for CI on the PR (lint, tests on 3 OSes × Python 3.11–3.14, build), then merge with
**Rebase and merge** so `main` gets exactly that commit. From then on, branch from the public
`main`. Never push `v1/engine`, `release/1.0`, `phase0/*` or any branch created before this
step, and never merge them into `main`.

### A6. Rehearse on TestPyPI

```powershell
git switch main; git pull
git tag -a v1.0.0rc1 -m "perceptos 1.0.0rc1"
git push origin v1.0.0rc1
```

The publish workflow checks the tag against `__version__` ("1.0.0"), builds 1.0.0rc1, checks
the distributions and every model URL, runs the clean-install smoke test (3 OSes × 4 Pythons,
every task on real models) and uploads to TestPyPI. Then, in a fresh venv outside the repo:

```powershell
py -3.12 -m venv $env:TEMP\pt-rc; & "$env:TEMP\pt-rc\Scripts\Activate.ps1"
pip install -i https://test.pypi.org/simple/ --extra-index-url https://pypi.org/simple/ "perceptos==1.0.0rc1"
cd $env:TEMP; python <repo>\scripts\smoke.py --work $env:TEMP\pt-smoke
deactivate
```

Check https://test.pypi.org/project/perceptos/: README renders, links work, classifiers,
licence, Python versions. For a retry, use `v1.0.0rc2` (versions can't be reused).

## B. Launch day

### B1. Last checks

```powershell
git switch main; git pull
pip install -e ".[dev,server]"
pytest -q; ruff check src tests shim; mypy
python scripts\check_model_urls.py
Remove-Item -Recurse -Force dist, build -ErrorAction SilentlyContinue
python -m build; twine check --strict dist/*; python scripts\check_dist.py dist
```

All must pass, and CI must be green on `main`.

### B2. Date the changelog

In `CHANGELOG.md`, change `## [1.0.0] - Unreleased` to today's date. Commit, open a PR, merge.

### B3. Tag and publish perceptos

```powershell
git switch main; git pull
git tag -a v1.0.0 -m "perceptos 1.0.0"
git push origin v1.0.0
```

Actions → publish: build, model URLs and the smoke matrix must pass, then **approve** the
`pypi` deployment.

### B4. Verify the release

```powershell
py -3.12 -m venv $env:TEMP\pt-final; & "$env:TEMP\pt-final\Scripts\Activate.ps1"
pip install perceptos==1.0.0
perceptos --version
cd $env:TEMP; python <repo>\scripts\smoke.py --work $env:TEMP\pt-final-smoke
deactivate
```

Check https://pypi.org/project/perceptos/.

### B5. GitHub release

```powershell
python -c "import re,pathlib; s=pathlib.Path('CHANGELOG.md').read_text(encoding='utf-8'); print(re.search(r'## \[1\.0\.0\].*?\n(.*?)\n## ', s, re.S).group(1))" > $env:TEMP\notes.md
gh release create v1.0.0 --verify-tag --title "perceptos 1.0.0" --notes-file $env:TEMP\notes.md
```

### B6. The final horasis release (2.0.0, a shim)

`shim/` builds `horasis` 2.0.0: it depends on `perceptos>=1.0,<2`, warns on
`import horasis` (`FutureWarning`), keeps `horasis.*` imports, `HorasisError` and the
`horasis` command working, and copies `HORASIS_*` variables to `PERCEPTOS_*`. Its PyPI page is
`shim/README.md`. perceptos 1.0.0 must be on PyPI first.

1. Dry run: Actions → publish-horasis → Run workflow. It builds the shim, installs it with
   perceptos from PyPI in a clean venv and checks the warning, the command and the alias.
2. Publish:

   ```powershell
   git tag -a horasis-v2.0.0 -m "horasis 2.0.0: now perceptos"
   git push origin horasis-v2.0.0
   ```

   Approve the `pypi` deployment.
3. Verify:

   ```powershell
   py -3.12 -m venv $env:TEMP\hz-final; & "$env:TEMP\hz-final\Scripts\pip" install horasis==2.0.0
   & "$env:TEMP\hz-final\Scripts\horasis" --version          # warns, prints the perceptos version
   & "$env:TEMP\hz-final\Scripts\python" -c "import horasis"   # FutureWarning
   ```

4. Don't yank horasis 1.0.x: users pinned to them keep working.

### B7. After launch

- Update the website and anything else that links to the horasis repository or PyPI page.
- Watch the issues for install problems on each OS.
- Run `python scripts\check_model_urls.py` (or Actions → Clean-install smoke) after any change
  to the registry or the bucket.

## When something goes wrong

- A broken release: yank it on pypi.org, fix it, release `1.0.1`. Never delete a release, and
  remember versions can never be reused.
- `invalid-publisher`: the owner, repository, workflow file or environment on PyPI doesn't
  match GitHub exactly (the repository name is the one at publish time, after A2).
- The tag doesn't match `__version__`: delete the tag (`git push origin :refs/tags/v1.0.0`;
  nothing was uploaded), fix the version, tag again.
- A model URL fails: nothing was uploaded; fix the bucket, then re-run the workflow.

## Versioning

Semantic versioning. Patch for fixes, minor for new features, major for breaking changes to
the public API (top-level exports, the response schema, `Config`) or behaviour. A new model
export gets a new SHA-256 and therefore a new URL; old URLs stay valid forever.
