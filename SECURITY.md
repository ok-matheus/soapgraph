# Security

This is research code for a Master's dissertation. It is not maintained as a product, but I still want to hear about
problems.

## Reporting

Please don't open a public issue for anything sensitive. Use GitHub's private reporting instead: go to the
**Security** tab of this repository and click **Report a vulnerability**. Only I can see what you send there.

Report privately if you find:

- a credential, token or API key anywhere in the repository;
- anything that looks like patient data, such as note text, admission or subject IDs, or per-admission results, in
  the code, the notebook outputs or the history. None of it should be here, so this is the report I care about most;
- a vulnerability in the code or in a pinned dependency that affects someone running the pipeline.

Bugs, questions and reproduction problems can go in a normal issue.

## What to expect

I'll reply when I can, usually within a couple of weeks. If you report patient data, I'll take the repository private
first and look into it after.

## Supported versions

Only the latest commit on `main` and the tagged release that matches the dissertation are looked after.
