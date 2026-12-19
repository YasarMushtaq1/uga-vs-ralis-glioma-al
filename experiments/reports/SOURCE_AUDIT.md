# RALMIS source audit

- Requested URL: `https://github.com/carinaschmidt/ralmis`
- Resolved repository: `https://github.com/ainairi/ralmis`
- Local frozen checkout: `third_party/ralmis_upstream`
- Branch: `master`
- Commit: `a0b065989a57b6a973b4eaa37eb6c739e8eb3209`
- Commit date: 2021-12-19T18:59:10+01:00
- Commit subject: `Deleted comments and unused files`
- Tracked files: 338
- Provenance: fork of `baumgach/ralis`; adaptation of `ArantxaCasanova/ralis`.
- License: **not declared**. No LICENSE, COPYING, or NOTICE file is tracked. No
  permission grant is inferred. Existing notices are preserved verbatim in the
  untouched checkout.

The checkout is kept unchanged. Local execution changes belong in `patches/`
or a generated working copy.

The repository describes a medical adaptation, while Casanova et al. (ICLR
2020) is the original non-medical semantic-segmentation method paper. The paper
must not be cited as reporting BraTS2018 results.

The README's public Google Drive folder for trained agents was checked on
2026-10-13/14 and returned HTTP 404. Therefore no upstream pretrained BraTS
agent was obtained; local agent training is the declared route.

## Tree

Generate the immutable full tree with:

```bash
git -C third_party/ralmis_upstream ls-tree -r --name-only a0b065989a57b6a973b4eaa37eb6c739e8eb3209
```
