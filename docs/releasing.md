# Releasing

Releases are published to PyPI by `.github/workflows/release.yml` when a tag
`v<version>` is pushed. The workflow uses PyPI trusted publishing (OpenID
Connect), so no API token is stored in the repository.

## One-time setup

1. On PyPI, open *Your account → Publishing* and add a **pending publisher**
   (it turns into a regular trusted publisher on the first upload, which also
   creates the project):
   - PyPI project name: `outofsample`
   - Owner: `calebdame`
   - Repository name: `outofsample`
   - Workflow name: `release.yml`
   - Environment name: `pypi`
2. On GitHub, open *Settings → Environments → New environment* and create an
   environment named `pypi`. Recommended: add yourself as a required reviewer
   (every publish then waits for approval) and restrict deployment to tags
   matching `v*`.

## Cutting a release

1. Set `version` in `pyproject.toml` (and the `__version__` fallback in
   `src/outofsample/__init__.py`) and move the `## Unreleased` entries in
   `CHANGELOG.md` under a `## <version> (<date>)` heading; merge to `main`.
2. Tag the merge commit and push the tag:

   ```bash
   git checkout main && git pull
   git tag v1.1.0
   git push origin v1.1.0
   ```

3. The workflow checks that the tag matches the `pyproject.toml` version,
   builds the sdist and wheel, runs `twine check`, runs the test suite against
   the installed wheel, publishes to PyPI (after environment approval, if
   configured) and creates a GitHub release with the built files.

A tag that does not match the package version fails the build job before
anything is published. PyPI never accepts the same version twice: to fix a bad
release, bump the version and tag again.
